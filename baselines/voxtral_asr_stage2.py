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
from whisper.normalizers import EnglishTextNormalizer
nz = EnglishTextNormalizer()
MODEL = os.environ.get("AA_VOXTRAL", "mistralai/Voxtral-Mini-3B-2507")

def pr(x):
    o = np.argsort(np.argsort(x)); return o / max(len(x) - 1, 1)
def clean(h):
    h = h or ''
    for m in ['\n', '</s>', '[/INST]', '[INST]']:
        i = h.find(m)
        if i >= 0: h = h[:i]
    return h.strip()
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
    p.add_argument('--obs_rows', default='all', choices=['last8', 'all'])
    p.add_argument('--model_id', default=MODEL)
    p.add_argument('--max_new_tokens', type=int, default=150)
    p.add_argument('--s1_rule', default='none', choices=('none','cov'))
    p.add_argument('--only', default='', help='comma-separated per-keep methods; full is always decoded')
    p.add_argument('--bench', default='librispeech', choices=('librispeech','fleurs','tedlium'))
    p.add_argument('--chunk_sec', type=float, default=60.0, help='tedlium only: long-form window length')
    p.add_argument('--whisper_id', default='openai/whisper-small.en', help='tedlium only: pseudo-reference ASR')
    p.add_argument('--selfdistill', action='store_true', help='train Stage-1 on the model own full-audio transcript (teacher-forced g), matching the Qwen deployable protocol')
    # Frozen per-model prior (e.g. priors/voxtral_mini_3b.npy) instead of an in-run ridge fit.
    p.add_argument('--use_prior', default='', help='path to the frozen universal prior (.npy); skips the in-run ridge')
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
        _or = slice(s, s+N) if a.obs_rows == 'all' else slice(-a.g_last, None)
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
        return clean(proc.tokenizer.decode(o[0], skip_special_tokens=True))

    if a.bench=='tedlium':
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
    if a.bench == 'tedlium':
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
            bt = (np.arange(N)*len(wav)/N).astype(int); bt2 = ((np.arange(N)+1)*len(wav)/N).astype(int)
            rms = np.array([float(np.sqrt(np.mean(wav[x:y]**2)+1e-12)) for x, y in zip(bt, bt2)])
            mx = a.max_new_tokens
            mK = min(N, max(2, int(N*a.r1)))
            idx1 = (np.sort(_stratified(np.arange(N), sc, mK)) if a.s1_rule == 'cov'
                    else np.sort(np.argsort(sc)[-mK:]))
            ev = emb(ids); seqm = torch.cat([ev[:s], e_feats[idx1], ev[e:]], 0).unsqueeze(0)
            am = torch.ones(seqm.shape[:2], dtype=torch.long, device=dev)
            om = model.language_model(inputs_embeds=seqm, attention_mask=am, output_attentions=True, use_cache=False, return_dict=True)
            _os = slice(s, s+mK) if a.obs_rows == 'all' else slice(-a.g_last, None)
            cum = np.sum([om.attentions[l][0, :, _os, s:s+mK].sum(dim=1).float().cpu().numpy() for l in range(2)], axis=0)
            obsS = pr(cum.sum(0)); conf = pr(cum.mean(0)/(cum.std(0)+1e-8)); rp = pr(sc[idx1])
            hr_short = hr_score(cap, mK, s, hq, hkv, hd)
            def E(idx): return e_feats.index_select(0, torch.tensor(np.sort(idx), device=dev, dtype=torch.long))
            def poolE(K):
                grp = np.array_split(np.arange(N), K); return torch.stack([e_feats[gi].mean(0) for gi in grp if len(gi)]).to(e_feats.dtype)
            full_hyp = gen(ids, s, e, e_feats, mx)
            # Record which TEDLIUM talk this window belongs to and its index in the global window
            # enumeration, the two fields `asr_longform.py` stores, so talk-level gold scoring never has
            # to infer the offset from --n_train.
            _gwin = _test_gwin[ti] if (a.bench == 'tedlium' and ti < len(_test_gwin)) else None
            acc['full'].append(wer(tx, full_hyp))
            rec = {'ref': tx, 'hyps': {'full': full_hyp}}
            if _gwin is not None:
                rec['gwin'] = _gwin
                rec['talk'] = _talk_of.get(_gwin)
            _divN = _diversity(ef)          # once per window; DART and the diversity arms reuse it
            if 'mK' in METH and (only is None or 'mK' in only):
                _hmk = gen(ids, s, e, E(idx1), mx)
                rec['hyps']['mK'] = _hmk; acc.setdefault('mK', []).append(wer(tx, _hmk))
            for k in keeps:
                K = max(1, int(N*k))
                # Every expression below is copied from asr_longform.py's selector block so the two
                # models are compared under the same rule, not under two implementations of it.
                sel = {'random': np.random.default_rng(1234 + (_gwin if _gwin is not None else ti)).permutation(N)[:K],
                       'vad': np.argsort(rms)[-K:],
                       'dart': _dart(ef, K),
                       's1': np.argsort(sc)[-K:], 's1_cov': _stratified(np.arange(N), sc, K),
                       's1_covdiv': _stratified(np.arange(N), pr(sc) + _divN, K),
                       's12': idx1[np.argsort(conf*obsS+(1-conf)*rp)[-K:]],
                       'fastvN': np.argsort(obs2)[-K:], 'trueg': np.argsort(g)[-K:],
                       'fastvS': idx1[np.argsort(obsS)[-K:]],
                       'headrouter': np.argsort(hr_full)[-K:],
                       'stage12hr': idx1[np.argsort(hr_short)[-K:]],
                       's12_hrprec': idx1[np.argsort(conf*pr(hr_short)+(1-conf)*rp)[-K:]]}
                for m, ix in sel.items():
                    if only is not None and m not in only: continue
                    hyp = gen(ids, s, e, E(ix), mx); rec['hyps'][f'{m}_{k}'] = hyp
                    acc[f'{m}_{k}'].append(wer(tx, hyp))
                if only is None or 'pool' in only:
                    hyp = gen(ids, s, e, poolE(K), mx); rec['hyps'][f'pool_{k}'] = hyp
                    acc[f'pool_{k}'].append(wer(tx, hyp))
            records.append(rec)
            if (ti+1) % 5 == 0: print(f"  {ti+1}/{len(test)} N={N} rho~{np.mean(rhos):.3f}", flush=True)
            # Write an atomic partial every 20 clips so an interrupted run loses at most 20 clips.
            if (ti+1) % 20 == 0:
                _mm = lambda v: float(np.mean(v)) if v else float('nan')
                _ck = {'partial': True, 'done': ti+1, 'n_target': len(test),
                       'model': 'voxtral-mini-3b', 'bench': a.bench, 'keeps': keeps,
                       'prior_target': a.prior_target, 'obs_rows': a.obs_rows,
                       'selfdistill': bool(a.selfdistill), 'n': len(acc['full']),
                       'test_rho': _mm(rhos), 'wer': {k: _mm(v) for k, v in acc.items() if v},
                       'records': records}
                os.makedirs(os.path.dirname(a.out), exist_ok=True)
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
           'prior_target': a.prior_target, 'obs_rows': a.obs_rows, 'selfdistill': bool(a.selfdistill),
           'r1': a.r1, 'bench': a.bench, 'keeps': keeps, 'selection_context': ('prompt_only_selfdistill' if a.selfdistill else 'prompt_only'),
           'max_new_tokens': a.max_new_tokens, 's1_rule': a.s1_rule, 'test_rho': m(rhos), 'use_prior': a.use_prior,
           'wer': {k: m(v) for k, v in acc.items() if v}, 'records': records}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, 'w'), indent=2)
    print("test_rho=%.3f full=%.3f" % (m(rhos), m(acc['full'])))
    for k in keeps:
        shown = [x for x in METH if acc[f'{x}_{k}']]
        print("keep %.2f: " % k + " ".join("%s=%.3f" % (x, m(acc[f'{x}_{k}'])) for x in shown))
    print("saved", a.out)

if __name__ == '__main__': main()
