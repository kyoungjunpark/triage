"""Triage Stage-2 on Voxtral-Mini-3B, a non-Qwen model family.

Arms include direct no-RoPE, Stage-1 + no-RoPE, and confidence-gated no-RoPE/PREC.
Selection is prompt-only and generation uses
a fixed cap independent of the reference transcript.
"""
import os, sys, json, argparse, glob, tempfile, math
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr_nll import load_ls
from probe_learnability import ridge_fit, ridge_pred, spearman
# `s1:cov` is the arm the published Qwen long-form rows bold, and it is a distinct selector
# rather than a mode of `s1`. Imported from the Qwen source so both architectures are scored
# on one definition.
from asr_full_matrix import _stratified, _dart, _diversity
from asr_full_matrix_rb import _rb_cont_hooks, _rb_tsm   # one definition of the continued and speed-up arms
from early_cut_validate import get_core as _rb_get_core
from whisper.normalizers import EnglishTextNormalizer
nz = EnglishTextNormalizer()
MODEL = os.environ.get("AA_VOXTRAL", "mistralai/Voxtral-Mini-3B-2507")

def _rb_windows(TED, chunk_sec, talks):
    """every second of every requested talk as (wav, talk, window); a tail under 1 s joins
    the window before it (the release stride dropped each talk's last 15 s and all of talk 3)."""
    import io as _io, pyarrow.parquet as _pq, soundfile as _sf
    out = []; ti = -1
    for b_ in _pq.ParquetFile(TED).iter_batches(batch_size=1, columns=['audio']):
        for au in b_.to_pydict()['audio']:
            ti += 1
            if talks and ti not in talks:
                continue
            w, sr = _sf.read(_io.BytesIO(au['bytes'])); w = np.asarray(w, np.float32)
            if w.ndim > 1: w = w.mean(1)
            assert sr == 16000, sr
            L = int(chunk_sec * sr); st = list(range(0, len(w), L))
            if len(st) > 1 and len(w) - st[-1] < sr: st.pop()
            for j, s0 in enumerate(st):
                out.append((w[s0:(st[j + 1] if j + 1 < len(st) else len(w))], ti, j))
    return out


def _rb_nvalid(N, wav, sr=16000):
    """tokens that carry signal: Voxtral pads to whole 30-s windows (asr_full_matrix.n_valid_tokens)."""
    dur = len(wav) / float(sr)
    rate = N / (30.0 * max(1, int(np.ceil(dur / 30.0))))
    return int(min(N, max(1, np.ceil(dur * rate))))


def _rb_strat_valid(score, K, nv):
    """bin coverage over the first nv (non-padded) tokens (asr_full_matrix._strat_valid)."""
    nv = max(1, min(int(nv), len(score)))
    if K >= nv:
        rest = [int(i) for i in np.argsort(score)[::-1] if i >= nv][:K - nv]
        return np.array(sorted(list(range(nv)) + rest))
    return _stratified(np.arange(nv), score[:nv], K)


def pr(x):
    o = np.argsort(np.argsort(x)); return o / max(len(x) - 1, 1)
import re as _re
_RB_PREAMBLE = _re.compile(r"^\W*(here'?s|here is|sure|certainly|below is|transcri)[^\n]{0,80}:\W*$", _re.I)
def clean(h):
    """Cut at conversation markers, drop a leading preamble line ("Here's the transcribed audio:",
    "**Transcription:**") and keep every other line. On a 60 s window Voxtral often answers with such a line
    and then the transcript in paragraphs; the short-clip rule (first line only) kept the preamble and dropped
    the transcript on 35% of the full-audio windows."""
    h = h or ''
    for m in ['</s>', '[/INST]', '[INST]']:
        i = h.find(m)
        if i >= 0: h = h[:i]
    ls = [l.strip() for l in h.split('\n') if l.strip()]
    if ls and _RB_PREAMBLE.match(ls[0]): ls = ls[1:]
    return ' '.join(ls)
_RB_RAW = {}   # the last decode before clean(), stored per arm as rec['raw']
def wer(ref, hyp):
    r, h = nz(ref).split(), nz(clean(hyp)).split()
    if not r: return 0.0
    prev = list(range(len(h)+1))
    for i in range(1, len(r)+1):
        cur = [i] + [0]*len(h)
        for j in range(1, len(h)+1):
            cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+(r[i-1] != h[j-1]))
        prev = cur
    return prev[len(h)]/len(r)

def softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / (ex.sum(axis=1, keepdims=True) + 1e-12)

def hr_score(cap, n, start, hq, hkv, hd):
    """Uniform-head content QK after removing RoPE, following HeadRouter."""
    q = cap['q'][0].float().cpu().numpy()
    k = cap['k'][0].float().cpu().numpy()
    end = start + n
    qh = q.reshape(q.shape[0], hq, hd)
    kh = k.reshape(k.shape[0], hkv, hd)
    group = max(1, hq // hkv)
    per_head = np.zeros((hq, n))
    for h in range(hq):
        logits = (qh[end:, h] @ kh[start:end, h // group].T) / math.sqrt(hd)
        per_head[h] = softmax_rows(logits).mean(axis=0)
    return per_head.mean(axis=0)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_train', type=int, default=120); p.add_argument('--n_test', type=int, default=100)
    p.add_argument('--keeps', default='0.65,0.35'); p.add_argument('--r1', type=float, default=0.85)
    p.add_argument('--g_last', type=int, default=8); p.add_argument('--min_sec', type=float, default=4.0)
    # Stage-1 target: the deployed audio-row target only (see the README).
    p.add_argument('--prior_target', default='audio', choices=['audio'])
    # Stage-2's query rows: 'all' = every row, as asr_full_matrix_rb.py; 'shortlist' = the
    # shortlist's own rows; 'last8' = the last g_last rows.
    p.add_argument('--obs_rows', default='all', choices=['all', 'shortlist', 'last8'])
    # FastV_N's rows over all N: 'trailing' = the last min(g_last, suffix) rows, as the other runners;
    # 'audio' = the audio rows
    p.add_argument('--fastv_rows', default='trailing', choices=['trailing', 'audio'])
    p.add_argument('--model_id', default=MODEL)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--s1_rule', default='none', choices=('none','cov'))
    p.add_argument('--only', default='', help='comma-separated per-keep methods; full is always decoded')
    p.add_argument('--bench', default='librispeech', choices=('librispeech','fleurs','tedlium'))
    p.add_argument('--chunk_sec', type=float, default=60.0, help='tedlium only: long-form window length')
    p.add_argument('--whisper_id', default='openai/whisper-small.en', help='tedlium only: pseudo-reference ASR')
    p.add_argument('--selfdistill', action='store_true', help='train Stage-1 on the model own full-audio transcript (teacher-forced g), matching the Qwen deployable protocol')
    # Frozen per-model prior (e.g. priors/voxtral_mini_3b.npy) instead of an in-run ridge fit.
    p.add_argument('--use_prior', default='', help='path to the frozen universal prior (.npy); skips the in-run ridge')
    p.add_argument('--all_windows', action='store_true', help='every window of --talks, gold-scored later')
    p.add_argument('--talks', default='', help='comma list of talk indices (default: all)')
    p.add_argument('--first_keep_methods', default='', help='at the FIRST keep, run only these arms')
    p.add_argument('--out', default='./audio_attn/results/voxtral_asr_stage2.json')
    a = p.parse_args(); dev = 'cuda'; keeps = [float(x) for x in a.keeps.split(',')]
    only = set(x for x in a.only.split(',') if x) or None
    from transformers import VoxtralForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model_id)
    model = VoxtralForConditionalGeneration.from_pretrained(a.model_id, dtype=torch.bfloat16, attn_implementation='eager')
    model.requires_grad_(False); model.to(dev).eval()
    ATOK = model.config.audio_token_id; emb = model.get_input_embeddings()
    decoder = model.language_model.get_decoder()
    layers = decoder.layers
    attn = layers[min(1, len(layers) - 1)].self_attn
    hq = model.config.text_config.num_attention_heads
    hkv = model.config.text_config.num_key_value_heads
    hd = getattr(model.config.text_config, 'head_dim', None) or attn.q_proj.out_features // hq
    cap = {}
    attn.q_proj.register_forward_hook(lambda _m, _i, out: cap.__setitem__('q', out.detach()))
    attn.k_proj.register_forward_hook(lambda _m, _i, out: cap.__setitem__('k', out.detach()))
    print(f'no-RoPE hook: layer=1 Hq={hq} Hkv={hkv} hd={hd}', flush=True)
    tmpd = tempfile.mkdtemp()

    def build(wav):
        fn = os.path.join(tmpd, 'a.wav'); sf.write(fn, wav, 16000)
        conv = [{"role": "user", "content": [{"type": "audio", "path": fn}, {"type": "text", "text": "Transcribe the audio."}]}]
        inp = proc.apply_chat_template(conv, return_tensors='pt')
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}

    def build_tf(wav, text):
        """Prompt + the model's own transcript appended, so g is read over transcript tokens
        (teacher-forced target), matching the Qwen deployable self-distillation protocol."""
        fn = os.path.join(tmpd, 'a.wav'); sf.write(fn, wav, 16000)
        conv = [{"role": "user", "content": [{"type": "audio", "path": fn}, {"type": "text", "text": "Transcribe the audio."}]},
                {"role": "assistant", "content": [{"type": "text", "text": text}]}]
        try:
            inp = proc.apply_chat_template(conv, return_tensors='pt', continue_final_message=True)
        except TypeError:
            inp = proc.apply_chat_template(conv, return_tensors='pt')
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}

    @torch.no_grad()
    def gpass_tf(wav, text, ntail):
        """g over the last `ntail` (transcript) token rows."""
        inp = build_tf(wav, text); ids = inp['input_ids'][0]
        pos = (ids == ATOK).nonzero(as_tuple=True)[0]; s, e = int(pos[0]), int(pos[-1])+1; Ntok = e - s
        if inp['input_features'].dtype != torch.bfloat16: inp['input_features'] = inp['input_features'].to(torch.bfloat16)
        e_all = model.get_audio_features(inp['input_features'])
        if e_all.dim() == 3: e_all = e_all.reshape(-1, e_all.shape[-1])
        N = min(Ntok, e_all.shape[0]); e_feats = e_all[:N]
        out = model(**inp, output_attentions=True, use_cache=False, return_dict=True)
        L = max(1, min(ntail, ids.shape[0]-e))
        g = torch.zeros(N, device=dev)
        for att in out.attentions: g += att[0, :, -L:, s:s+N].sum(dim=(0, 1)).float()
        del out; torch.cuda.empty_cache()
        return g.cpu().numpy(), e_feats

    @torch.no_grad()
    def gpass(wav):
        inp = build(wav); ids = inp['input_ids'][0]
        pos = (ids == ATOK).nonzero(as_tuple=True)[0]; s, e = int(pos[0]), int(pos[-1])+1; Ntok = e - s
        if inp['input_features'].dtype != torch.bfloat16: inp['input_features'] = inp['input_features'].to(torch.bfloat16)
        e_all = model.get_audio_features(inp['input_features'])  # [M,H]
        if e_all.dim() == 3: e_all = e_all.reshape(-1, e_all.shape[-1])
        N = min(Ntok, e_all.shape[0]); e_feats = e_all[:N]
        out = model(**inp, output_attentions=True, use_cache=False, return_dict=True)
        g = torch.zeros(N, device=dev); obs2 = torch.zeros(N, device=dev)
        _tr = slice(s, s+N) if a.prior_target == 'audio' else slice(-a.g_last, None)
        _or = slice(s, s+N) if a.fastv_rows == 'audio' else slice(-min(a.g_last, max(1, ids.shape[0]-e)), None)
        for l, att in enumerate(out.attentions):
            g += att[0, :, _tr, s:s+N].sum(dim=(0, 1)).float()
            if l < 2: obs2 += att[0, :, _or, s:s+N].sum(dim=(0, 1)).float()
        hr = hr_score(cap, N, s, hq, hkv, hd)
        return g.cpu().numpy(), obs2.cpu().numpy(), hr, e_feats, ids, s, e, N

    @torch.no_grad()
    def gen(ids, s, e, sub_embed, mx):
        ev = emb(ids); seq = torch.cat([ev[:s], sub_embed, ev[e:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        o = model.language_model.generate(inputs_embeds=seq, attention_mask=am, max_new_tokens=mx, do_sample=False, num_beams=1)
        _RB_RAW['last'] = proc.tokenizer.decode(o[0], skip_special_tokens=True)
        return clean(_RB_RAW['last'])
    _rb_layers = _rb_get_core(model.language_model)[1]
    def gen_cont(ids, s, e, sub_embed, keep_rel, mx):
        """gen() with the cut at layer 2, continued: layers 0-1 see sub_embed, and from
        layer 2 on only the prompt and sub_embed[keep_rel] go on (position ids and lower-layer cache kept)."""
        n_ = sub_embed.shape[0]; S_ = s + n_ + (ids.shape[0] - e)
        kp_ = list(range(s)) + [s + int(j) for j in np.sort(np.asarray(keep_rel))] + list(range(s + n_, S_))
        hs_ = _rb_cont_hooks(_rb_layers, 2, S_, torch.tensor(kp_, device=dev, dtype=torch.long))
        try:
            return gen(ids, s, e, sub_embed, mx)
        finally:
            for h_ in hs_: h_.remove()
    @torch.no_grad()
    def _rb_enc(wav):
        """the prompt and encoder output for a waveform, without gpass's attention forward."""
        inp = build(wav); ids = inp['input_ids'][0]
        pos = (ids == ATOK).nonzero(as_tuple=True)[0]; s, e = int(pos[0]), int(pos[-1])+1
        e_all = model.get_audio_features(inp['input_features'].to(torch.bfloat16))
        if e_all.dim() == 3: e_all = e_all.reshape(-1, e_all.shape[-1])
        return ids, s, e, e_all[:min(e - s, e_all.shape[0])]

    _talk_list = [int(x) for x in a.talks.split(',') if x.strip()]
    if a.bench=='tedlium' and a.all_windows:
        TED = os.environ.get('AA_TEDLIUM', './audio_attn/data/benchmarks/tedlium_long/data/test.parquet')
        _W = _rb_windows(TED, a.chunk_sec, set(_talk_list))
        if os.environ.get('AA_RB_WINS'):   # calibration windows: only the listed [talk, window] pairs
            _keepw = {tuple(x) for x in __import__('json').load(open(os.environ['AA_RB_WINS']))}
            _W = [x for x in _W if (x[1], x[2]) in _keepw]
            print(f'AA_RB_WINS: {len(_W)} of {len(_keepw)} listed windows found', flush=True)
        rows = [(x[0], '') for x in _W]; _meta = list(range(len(rows)))
        _chunk_talk = [x[1] for x in _W]; _chunk_win = [x[2] for x in _W]
        a.n_train = 0; a.n_test = len(rows)
        print('all_windows: %d windows, %.1f min, talks %s' % (len(rows), sum(len(x[0]) for x in _W) / 16000 / 60,
              sorted(set(_chunk_talk))), flush=True)
    elif a.bench=='tedlium':
        # Long-form: chunk TED talks into windows and use a Whisper pseudo-reference, exactly as in
        # the Qwen long-form protocol (chunks have no aligned gold transcript).
        import io, pyarrow.parquet as pq
        from transformers import pipeline
        TED = os.environ.get('AA_TEDLIUM', './audio_attn/data/benchmarks/tedlium_long/data/test.parquet')
        need = a.n_train + a.n_test
        chunks = []; _chunk_talk = []          # window -> which talk it came from
        _ti = -1
        for b in pq.ParquetFile(TED).iter_batches(batch_size=2, columns=['audio']):
            for au in b.to_pydict()['audio']:
                _ti += 1
                w0, sr0 = sf.read(io.BytesIO(au['bytes'])); w0 = np.asarray(w0, np.float32)
                if w0.ndim > 1: w0 = w0.mean(1)
                Lw = int(a.chunk_sec*sr0)
                for st in range(0, len(w0)-int(15*sr0), Lw):
                    chunks.append(w0[st:st+Lw]); _chunk_talk.append(_ti)
                    if len(chunks) >= need: break
                if len(chunks) >= need: break
            if len(chunks) >= need: break
        asr = pipeline('automatic-speech-recognition', model=a.whisper_id, device=0, chunk_length_s=30)
        rows = [(c, asr(c.copy())['text'].strip()) for c in chunks]
        del asr; torch.cuda.empty_cache()
        # The row filter below can drop a window, and a dropped window silently shifts every later
        # window's identity -- which is what talk-level gold scoring keys on. Carry the global index
        # through the filter instead of reconstructing it from --n_train afterwards.
        _meta = list(range(len(rows)))
        print('tedlium chunks=%d chunk_sec=%.0f talks=%d' % (len(rows), a.chunk_sec, _ti + 1), flush=True)
    elif a.bench=='fleurs':
        from msweep_ablation_asr import load_bench as _lb
        # load_bench returns (wav, text, lang); this path needs the first two.
        rows = [(r[0], r[1]) for r in _lb('fleurs', a.n_train + a.n_test + 150)]
    else:
        rows = load_ls(a.n_train + a.n_test + 150)
    if a.bench == 'tedlium' and a.all_windows:   # no filter: every window is scored
        _talk_of = {g: _chunk_talk[g] for g in _meta}
    elif a.bench == 'tedlium':
        _keep = [i for i, (w, t) in enumerate(rows)
                 if len(w)/16000 >= a.min_sec and t and len(nz(t).split()) >= 3]
        if len(_keep) != len(rows):
            print('tedlium: row filter dropped %d of %d windows' % (len(rows)-len(_keep), len(rows)), flush=True)
        _meta = [_meta[i] for i in _keep]; rows = [rows[i] for i in _keep]
        _talk_of = {g: _chunk_talk[g] for g in _meta}
    else:
        _talk_of = {}
        rows = [(w, t) for (w, t) in rows if len(w)/16000 >= a.min_sec and t and len(nz(t).split()) >= 3]
        _meta = list(range(len(rows)))
    train, test = rows[:a.n_train], rows[a.n_train:a.n_train+a.n_test]
    _test_gwin = _meta[a.n_train:a.n_train+a.n_test]
    print(f"train={len(train)} test={len(test)} ATOK={ATOK}", flush=True)
    if a.bench == 'tedlium' and _test_gwin:
        print('test windows %d..%d over talks %s'
              % (_test_gwin[0], _test_gwin[-1], sorted({_talk_of[g] for g in _test_gwin})), flush=True)

    Xtr, ytr = [], []
    for wav, tx in train:
        try:
            if a.selfdistill:
                g0, _, _, e0, ids0, s0, e0i, N0 = gpass(wav)
                own = gen(ids0, s0, e0i, e0[:N0], a.max_new_tokens)      # model's OWN transcript
                ntail = max(8, len(proc.tokenizer(own)['input_ids']))
                g, e_feats = gpass_tf(wav, own, ntail)
            else:
                g, _, _, e_feats, _, _, _, _ = gpass(wav)
            Xtr.append(e_feats.float().cpu().numpy()); ytr.append((g - g.mean())/(g.std()+1e-6))
        except Exception as ex: torch.cuda.empty_cache(); print("train err", str(ex)[:90], flush=True)
    if a.use_prior:
        w = np.load(os.path.expanduser(a.use_prior)); tr_rho = float('nan')
        print('prior: LOADED %s shape=%s (no in-run fit)' % (a.use_prior, w.shape), flush=True)
    else:
        w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
        tr_rho = float(np.mean([spearman(ridge_pred(w, x), y) for x, y in zip(Xtr, ytr)]))
        print(f"prior fit on {len(Xtr)}; train rho~{tr_rho:.3f}", flush=True)

    # The same arms as the Qwen long-form runs, plus `trueg` (the oracle) and `stage12hr`.
    # `fastvN` ranks over all N, the same arm `asr_longform.py` calls `fastvN`.
    METH = ['mK', 'pool', 'random', 'vad', 'dart', 's1', 's1_cov', 's1_covdiv', 's12',
            'fastvN', 'fastvS', 'headrouter', 's12_hrprec', 'trueg', 'stage12hr']
    acc = {f'{m}_{k}': [] for m in METH for k in keeps}; acc['full'] = []
    rng = np.random.default_rng(0); rhos = []; records = []
    for ti, (wav, tx) in enumerate(test):
        try:
            g, obs2, hr_full, e_feats, ids, s, e, N = gpass(wav)
            if N < 16: continue
            ef = e_feats.float().cpu().numpy(); sc = ridge_pred(w, ef)
            rhos.append(spearman(sc, (g-g.mean())/(g.std()+1e-6)))
            NV = _rb_nvalid(N, wav) if os.environ.get('AA_RB_REALTOK') else N   # real-audio tokens
            bt = (np.arange(NV)*len(wav)/NV).astype(int); bt2 = ((np.arange(NV)+1)*len(wav)/NV).astype(int)
            rms = np.array([float(np.sqrt(np.mean(wav[x:y]**2)+1e-12)) for x, y in zip(bt, bt2)])
            mx = a.max_new_tokens
            mK = min(NV, max(2, int(NV*a.r1)))
            idx1 = (np.sort(_stratified(np.arange(NV), sc[:NV], mK)) if a.s1_rule == 'cov'
                    else np.sort(np.argsort(sc[:NV])[-mK:]))
            ev = emb(ids); seqm = torch.cat([ev[:s], e_feats[idx1], ev[e:]], 0).unsqueeze(0)
            am = torch.ones(seqm.shape[:2], dtype=torch.long, device=dev)
            om = model.language_model(inputs_embeds=seqm, attention_mask=am, output_attentions=True, use_cache=False, return_dict=True)
            _os = (slice(None, None) if a.obs_rows == 'all' else slice(s, s+mK) if a.obs_rows == 'shortlist'
                   else slice(-a.g_last, None))
            cum = np.sum([om.attentions[l][0, :, _os, s:s+mK].sum(dim=1).float().cpu().numpy() for l in range(2)], axis=0)
            obsS = pr(cum.sum(0)); conf = pr(cum.mean(0)/(cum.std(0)+1e-8)); rp = pr(sc[idx1])
            hr_short = hr_score(cap, mK, s, hq, hkv, hd)
            def E(idx): return e_feats.index_select(0, torch.tensor(np.sort(idx), device=dev, dtype=torch.long))
            def poolE(K):
                grp = np.array_split(np.arange(NV), K); return torch.stack([e_feats[gi].mean(0) for gi in grp if len(gi)]).to(e_feats.dtype)
            full_hyp = gen(ids, s, e, e_feats, mx); full_raw = _RB_RAW['last']
            if os.environ.get('AA_RB_VALCONT'):   # keeping every token must reproduce gen()
                print(f'[valcont] window N={N} keep-all==gen {gen_cont(ids, s, e, e_feats, np.arange(N), mx) == full_hyp}', flush=True)
            # Record which TEDLIUM talk this window belongs to and its index in the global window
            # enumeration, the two fields `asr_longform.py` stores, so talk-level gold scoring never has
            # to infer the offset from --n_train.
            _gwin = _test_gwin[ti] if (a.bench == 'tedlium' and ti < len(_test_gwin)) else None
            acc['full'].append(wer(tx, full_hyp))
            rec = {'ref': tx, 'hyps': {'full': full_hyp}, 'raw': {'full': full_raw}}
            if _gwin is not None:
                rec['gwin'] = _gwin
                rec['talk'] = _talk_of.get(_gwin)
                if a.all_windows: rec.update(win=_chunk_win[_gwin], N=int(N), NV=int(NV), sec=round(len(wav) / 16000, 2))
            _divN = _diversity(ef)          # once per window; DART and the diversity arms reuse it
            if 'mK' in METH and (only is None or 'mK' in only):
                _hmk = gen(ids, s, e, E(idx1), mx)
                rec['hyps']['mK'] = _hmk; rec['raw']['mK'] = _RB_RAW['last']; acc.setdefault('mK', []).append(wer(tx, _hmk))
            for k in keeps:
                # The expressions below follow asr_longform.py's selector block, with one difference:
                # s1_cov ranks only the speech span (_rb_strat_valid, first n_valid tokens), while every
                # other selector ranks all N tokens, the 30-s window padding included.
                K = max(1, int(NV*k))
                sel = {'random': np.random.default_rng(1234 + (_gwin if _gwin is not None else ti)).permutation(NV)[:K],
                       'vad': np.argsort(rms)[-K:],
                       'dart': _dart(ef[:NV], K),
                       's1': np.argsort(sc[:NV])[-K:], 's1_cov': _rb_strat_valid(sc, K, _rb_nvalid(N, wav)),   # speech span only
                       's1_covdiv': _stratified(np.arange(N), pr(sc) + _divN, K),
                       's12': idx1[np.argsort(conf*obsS+(1-conf)*rp)[-K:]],
                       'fastvN': np.argsort(obs2[:NV])[-K:], 'trueg': np.argsort(g)[-K:],
                       'fastvS': idx1[np.argsort(obsS)[-K:]],
                       'headrouter': np.argsort(hr_full[:NV])[-K:],
                       'stage12hr': idx1[np.argsort(hr_short)[-K:]],
                       's12_hrprec': idx1[np.argsort(conf*pr(hr_short)+(1-conf)*rp)[-K:]]}
                _fk = set(a.first_keep_methods.split(',')) if (a.first_keep_methods and k == keeps[0]) else None
                for m, ix in sel.items():
                    if only is not None and m not in only: continue
                    if _fk is not None and m not in _fk: continue
                    rec.setdefault('K', {})[f'{m}_{k}'] = int(len(ix))
                    hyp = gen(ids, s, e, E(ix), mx); rec['hyps'][f'{m}_{k}'] = hyp; rec['raw'][f'{m}_{k}'] = _RB_RAW['last']
                    acc[f'{m}_{k}'].append(wer(tx, hyp))
                if (only is None or 'pool' in only) and (_fk is None or 'pool' in _fk):
                    hyp = gen(ids, s, e, poolE(K), mx); rec['hyps'][f'pool_{k}'] = hyp; rec['raw'][f'pool_{k}'] = _RB_RAW['last']
                    acc[f'pool_{k}'].append(wer(tx, hyp))
                # the same scores, cut at layer 2 and continued; the two-stage cut likewise
                _wn = lambda m_: only is not None and m_ in only and (_fk is None or m_ in _fk)
                _cont = {}
                if _wn('fastvN_cont'): _cont['fastvN_cont'] = (e_feats, np.argsort(obs2[:NV])[-K:])
                if _wn('headrouter_cont'): _cont['headrouter_cont'] = (e_feats, np.argsort(hr_full[:NV])[-K:])
                if _wn('fastvS_cont'): _cont['fastvS_cont'] = (E(idx1), np.argsort(obsS)[-K:])
                if _wn('s12_cont'): _cont['s12_cont'] = (E(idx1), np.argsort(conf*obsS+(1-conf)*rp)[-K:])
                for m, (sub_, rel_) in _cont.items():
                    rec.setdefault('K', {})[f'{m}_{k}'] = int(len(rel_))
                    hyp = gen_cont(ids, s, e, sub_, rel_, mx); rec['hyps'][f'{m}_{k}'] = hyp; rec['raw'][f'{m}_{k}'] = _RB_RAW['last']
                    acc.setdefault(f'{m}_{k}', []).append(wer(tx, hyp))
                if _wn('speed'):   # sped up (pitch kept) to at most K speech tokens
                    _nv = _rb_nvalid(N, wav); _tgt = min(_nv, K); _f = max(1.0, _nv / K)
                    for _try in range(3):
                        _w2 = _rb_tsm(wav, _f) if _f > 1.0 else wav
                        ids2, s2, e2, ef2 = _rb_enc(_w2); _n2 = _rb_nvalid(ef2.shape[0], _w2)
                        if _tgt - max(1, round(0.03 * _tgt)) <= _n2 <= _tgt or _f == 1.0: break   # within 3% below the target token count
                        _b = min(max((_nv / _f - _n2) / (1.0 - 1.0 / _f), -0.5 * _tgt), 0.5 * _nv)
                        _f = max(1.0, (_nv + _b) / (_tgt + _b))
                    _n2 = min(_n2, _tgt)
                    hyp = gen(ids2, s2, e2, ef2[:_n2], mx); rec['hyps'][f'speed_{k}'] = hyp; rec['raw'][f'speed_{k}'] = _RB_RAW['last']
                    acc.setdefault(f'speed_{k}', []).append(wer(tx, hyp))
                    rec.setdefault('rb_speed', {})[str(k)] = [int(N), int(K), int(_nv), int(_n2), round(float(_f), 4)]
            records.append(rec)
            if (ti+1) % 5 == 0: print(f"  {ti+1}/{len(test)} N={N} rho~{np.mean(rhos):.3f}", flush=True)
            # Write an atomic partial every 20 clips so an interrupted run loses at most 20 clips.
            if (ti+1) % 20 == 0:
                _mm = lambda v: float(np.mean(v)) if v else float('nan')
                _ck = {'partial': True, 'done': ti+1, 'n_target': len(test),
                       'model': 'voxtral-mini-3b', 'bench': a.bench, 'keeps': keeps,
                       'prior_target': a.prior_target, 'obs_rows': a.obs_rows, 'fastv_rows': a.fastv_rows,
                       'selfdistill': bool(a.selfdistill), 'n': len(acc['full']),
                       'test_rho': _mm(rhos), 'wer': {k: _mm(v) for k, v in acc.items() if v},
                       'records': records}
                os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
                _tmp = a.out + '.ckpt.tmp'
                json.dump(_ck, open(_tmp, 'w')); os.replace(_tmp, a.out + '.ckpt')
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print("OOM", ti, flush=True)
        except Exception as ex: torch.cuda.empty_cache(); print("err", str(ex)[:110], flush=True)
    m = lambda v: float(np.mean(v)) if v else float('nan')
    _n_exact = (len(acc['full']) == a.n_test)
    if not _n_exact:
        print(f"WARNING: ragged eval set {len(acc['full'])}/{a.n_test}", flush=True)
    out = {'model': 'voxtral-mini-3b', 'model_id': a.model_id, 'n': len(acc['full']), 'n_target': a.n_test, 'n_exact': _n_exact,
           **({'INVALID_RAGGED_N': f"{len(acc['full'])} of {a.n_test}"} if not _n_exact else {}),
           'prior_target': a.prior_target, 'obs_rows': a.obs_rows, 'fastv_rows': a.fastv_rows, 'selfdistill': bool(a.selfdistill),
           'r1': a.r1, 'bench': a.bench, 'keeps': keeps, 'selection_context': ('prompt_only_selfdistill' if a.selfdistill else 'prompt_only'),
           'max_new_tokens': a.max_new_tokens, 's1_rule': a.s1_rule, 'test_rho': m(rhos), 'use_prior': a.use_prior,
           'wer': {k: m(v) for k, v in acc.items() if v}, 'records': records,
           'partial': False, 'rb': {'all_windows': a.all_windows, 'talks': _talk_list, 'prior_npy': a.use_prior,
                                    'first_keep_methods': a.first_keep_methods, 'n_windows': len(test)}}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); json.dump(out, open(a.out, 'w'), indent=2)
    print("test_rho=%.3f full=%.3f" % (m(rhos), m(acc['full'])))
    for k in keeps:
        shown = [x for x in METH if acc[f'{x}_{k}']]
        print("keep %.2f: " % k + " ".join("%s=%.3f" % (x, m(acc[f'{x}_{k}'])) for x in shown))
    print("saved", a.out)

if __name__ == '__main__': main()
