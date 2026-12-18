"""Phi-4-multimodal on LibriSpeech and TEDLIUM long-form ASR.
(1) cross-tower rho: ridge on Phi-4 audio embeds predicts Phi-4's aggregate attention g.
(2) ASR transfer: free-decode WER for full audio vs each selector at keep rates.
Phi-4 is loaded through model_loader.load_thinker, which adapts its remote code to the pinned transformers;
the spliced-embeds forward needs input_mode=SPEECH(2) (else the speech LoRA is off).
"""
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers.cache_utils import DynamicCache
if not hasattr(DynamicCache, 'get_usable_length'):
    DynamicCache.get_usable_length = lambda self, n, layer_idx=0: self.get_seq_length(layer_idx)
from model_loader import load_thinker
from asr_nll import load_ls
from probe_learnability import ridge_fit, ridge_pred
# Selector rules are imported from asr_full_matrix so both architectures use one definition.
from asr_full_matrix import _stratified, _dart, _diversity
from asr_full_matrix_rb import _rb_cont_hooks, _rb_tsm   # one definition of the continued and speed-up arms
from early_cut_validate import get_core as _rb_get_core
from whisper.normalizers import EnglishTextNormalizer
nz = EnglishTextNormalizer()
PHI = os.environ.get("AA_PHI4", "microsoft/Phi-4-multimodal-instruct")
SPEECH = 2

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


LONG = {'on': False}   # long-form transcripts span multiple lines; don't truncate at the first newline
def clean(h):
    h = h or ''
    for m in (['\nHuman', 'Human:', '<|end|>', '<|user|>', 'Assistant:'] if LONG['on']
              else ['\nHuman', 'Human:', '\n\n', '<|end|>', '<|user|>', 'Assistant:']):
        i = h.find(m)
        if i >= 0: h = h[:i]
    if LONG['on']: return ' '.join(h.split())
    return h.split('\n')[0].strip()
def spearman(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
def wer(ref, hyp):
    r, h = nz(ref).split(), nz(clean(hyp)).split()
    if not r: return 0.0
    d = np.zeros((len(r)+1, len(h)+1), int); d[:,0]=np.arange(len(r)+1); d[0,:]=np.arange(len(h)+1)
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return d[len(r),len(h)]/len(r)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n_train', type=int, default=30); p.add_argument('--n_test', type=int, default=15)
    # g_last 8 as in the other runners
    p.add_argument('--keeps', default='0.65,0.5,0.35'); p.add_argument('--g_last', type=int, default=8)
    p.add_argument('--r1', type=float, default=0.85); p.add_argument('--L', type=int, default=2)
    # Stage-1 target: the deployed audio-row target only (see the README).
    p.add_argument('--prior_target', default='audio', choices=['audio'])
    # Stage-2's query rows: 'all' = every row, as asr_full_matrix_rb.py; 'shortlist' = the
    # shortlist's own rows; 'last8' = the last g_last rows.
    p.add_argument('--obs_rows', default='all', choices=['all', 'shortlist', 'last8'])
    # FastV_N's rows over all N: 'trailing' = the last min(g_last, suffix) rows, as the other runners;
    # 'audio' = the audio rows
    p.add_argument('--fastv_rows', default='trailing', choices=['trailing', 'audio'])
    p.add_argument('--methods', default='s1,s12,fastvS'); p.add_argument('--tag', default='')
    p.add_argument('--s1_rule', default='none', choices=('none','cov'))
    p.add_argument('--selfdistill', action='store_true', help='train Stage-1 on the model own full-audio transcript (teacher-forced g)')
    # TEDLIUM long-form, with the protocol asr_longform.py uses for the Qwen models: chunk whole
    # talks into `chunk_sec` windows, take a Whisper pseudo-reference per window, and score corpus
    # WER over the concatenation.
    p.add_argument('--bench', default='librispeech', choices=('librispeech', 'tedlium'))
    p.add_argument('--chunk_sec', type=float, default=60.0, help='tedlium only: window length')
    p.add_argument('--whisper_id', default='openai/whisper-small.en',
                   help='tedlium only: pseudo-reference ASR')
    p.add_argument('--longform_sec', type=float, default=0.0,
                   help='>0: splice consecutive LibriSpeech utterances (contiguous chapter audio) into ~this '
                        'many seconds per clip, with the concatenated gold text as reference.')
    p.add_argument('--max_new_tokens', type=int, default=512, help='per window; 0 = 2.2x the reference length (needs a reference)')
    # Frozen per-model prior (e.g. priors/phi4_multimodal.npy) instead of an in-run ridge fit.
    p.add_argument('--use_prior', default='', help='path to the frozen universal prior (.npy); skips the in-run ridge')
    p.add_argument('--all_windows', action='store_true', help='every window of --talks, gold-scored later')
    p.add_argument('--talks', default='', help='comma list of talk indices (default: all)')
    p.add_argument('--first_keep_methods', default='', help='at the FIRST keep, run only these arms')
    p.add_argument('--outdir', default=os.environ.get('RESULTS_DIR', './audio_attn/results'))
    a = p.parse_args(); dev = 'cuda'; keeps = [float(x) for x in a.keeps.split(',')]
    # The continued cut (gen_cont) and FastV's full-N observation are fixed at layer 2; --L only
    # moves Stage 2's observation, so any other value would mix depths.
    if a.L != 2: p.error('--L must be 2: the Stage-2 cut and FastV observation are fixed at layer 2')
    # Without a reference (e.g. --all_windows), --max_new_tokens 0 would cap every window at 30 tokens.
    if a.max_new_tokens <= 0 and a.all_windows:
        p.error('--max_new_tokens 0 needs a reference; with --all_windows pass a fixed cap (e.g. 512)')
    os.makedirs(a.outdir, exist_ok=True)
    LONG['on'] = a.longform_sec > 0 or a.all_windows   # a 60-s window spans lines: keep it all
    _talk_list = [int(x) for x in a.talks.split(',') if x.strip()]
    import io, contextlib   # the loader only warns when the speech LoRA is missing; refuse instead
    _lbuf = io.StringIO()
    with contextlib.redirect_stdout(_lbuf):
        proc, model, audio_tok = load_thinker(PHI, 'phi4', dev, attn='eager')
    print(_lbuf.getvalue(), end='', flush=True)
    if 'speech adapter loaded from' not in _lbuf.getvalue():
        raise RuntimeError('Phi-4 speech LoRA not loaded; refusing to run un-adapted')
    # ---- no-RoPE probe (HeadRouter-style) on the LM's layer 1, for the HeadR_N baseline ----
    import math as _math
    _HR={}
    def _smx(A): A=A-A.max(1,keepdims=True); ex=np.exp(A); return ex/(ex.sum(1,keepdims=True)+1e-12)
    try:
        _layers=None
        for _path in ('model.layers','model.model.layers','language_model.model.layers'):
            o=model
            try:
                for _p in _path.split('.'): o=getattr(o,_p)
                _layers=o; break
            except Exception: pass
        _at=_layers[min(1,len(_layers)-1)].self_attn
        _nh=model.config.num_attention_heads; _nkv=getattr(model.config,'num_key_value_heads',_nh)
        _hd=model.config.hidden_size//_nh
        if hasattr(_at,'qkv_proj'):
            _HR.update(cap={},hq=_nh,hkv=_nkv,hd=_hd,grp=max(1,_nh//max(1,_nkv)),fused=True)
            _at.qkv_proj.register_forward_hook(lambda m,i,o:_HR['cap'].__setitem__('qkv',o.detach()))
        else:
            _HR.update(cap={},hq=_nh,hkv=_nkv,hd=_hd,grp=max(1,_nh//max(1,_nkv)),fused=False)
            _at.q_proj.register_forward_hook(lambda m,i,o:_HR['cap'].__setitem__('q',o.detach()))
            _at.k_proj.register_forward_hook(lambda m,i,o:_HR['cap'].__setitem__('k',o.detach()))
        print('no-RoPE hook ok: hq=%d hkv=%d hd=%d fused=%s'%(_HR['hq'],_HR['hkv'],_HR['hd'],_HR['fused']),flush=True)
    except Exception as _e:
        print('no-RoPE hook unavailable:',str(_e)[:100],flush=True)
    def hr_full(N,s0):
        if not _HR or not _HR.get('cap'): return None
        hq,hkv,hd,grp=_HR['hq'],_HR['hkv'],_HR['hd'],_HR['grp']
        if _HR.get('fused'):
            if 'qkv' not in _HR['cap']: return None
            X=_HR['cap']['qkv'][0].float().cpu().numpy(); T=X.shape[0]
            Q=X[:, :hq*hd].reshape(T,hq,hd); K=X[:, hq*hd:hq*hd+hkv*hd].reshape(T,hkv,hd)
        else:
            if 'q' not in _HR['cap']: return None
            Q=_HR['cap']['q'][0].float().cpu().numpy(); K=_HR['cap']['k'][0].float().cpu().numpy(); T=Q.shape[0]
            Q=Q.reshape(T,hq,hd); K=K.reshape(T,hkv,hd)
        e0=s0+N; Qt=Q[e0:]
        if Qt.shape[0]==0: return None
        ph=np.zeros((hq,N))
        for h in range(hq):
            A=(Qt[:,h,:]@K[s0:e0,h//grp,:].T)/_math.sqrt(hd); ph[h]=_smx(A).mean(0)
        return ph.mean(0)
    emb = model.get_input_embeddings()
    print("Phi-4 loaded; audio_tok=", audio_tok, flush=True)
    if a.bench == 'tedlium' and a.all_windows:
        TED = os.environ.get('AA_TEDLIUM', './audio_attn/data/benchmarks/tedlium_long/data/test.parquet')
        _W = _rb_windows(TED, a.chunk_sec, set(_talk_list))
        if os.environ.get('AA_RB_WINS'):   # calibration windows: only the listed [talk, window] pairs
            _keepw = {tuple(x) for x in __import__('json').load(open(os.environ['AA_RB_WINS']))}
            _W = [x for x in _W if (x[1], x[2]) in _keepw]
            print(f'AA_RB_WINS: {len(_W)} of {len(_keepw)} listed windows found', flush=True)
        rows = [(x[0], '') for x in _W]; _meta = list(range(len(rows)))
        _talk_of = {g: _W[g][1] for g in _meta}; _chunk_win = [x[2] for x in _W]
        a.n_train = 0; a.n_test = len(rows)
        print('all_windows: %d windows, %.1f min, talks %s' % (len(rows), sum(len(x[0]) for x in _W) / 16000 / 60,
              sorted(set(_talk_of.values()))), flush=True)
    elif a.bench == 'tedlium':
        # Same construction as voxtral_asr_stage2.py: whole talks cut into fixed windows, each
        # window given a Whisper pseudo-reference. The 15-second guard drops the ragged tail of a
        # talk, which would otherwise enter as a short window with a long reference.
        import io, soundfile as sf, pyarrow.parquet as pq
        from transformers import pipeline as _hf_pipeline
        TED = os.environ.get('AA_TEDLIUM',
                             './audio_attn/data/benchmarks/tedlium_long/data/test.parquet')
        need = a.n_train + a.n_test
        chunks = []; _chunk_talk = []; _tix = -1
        for b_ in pq.ParquetFile(TED).iter_batches(batch_size=2, columns=['audio']):
            for au in b_.to_pydict()['audio']:
                _tix += 1
                w0, sr0 = sf.read(io.BytesIO(au['bytes'])); w0 = np.asarray(w0, np.float32)
                if w0.ndim > 1: w0 = w0.mean(1)
                Lw = int(a.chunk_sec * sr0)
                for st in range(0, len(w0) - int(15 * sr0), Lw):
                    chunks.append(w0[st:st + Lw]); _chunk_talk.append(_tix)
                    if len(chunks) >= need: break
                if len(chunks) >= need: break
            if len(chunks) >= need: break
        _asr = _hf_pipeline('automatic-speech-recognition', model=a.whisper_id, device=0,
                            chunk_length_s=30)
        rows = [(c, _asr(c.copy())['text'].strip()) for c in chunks]
        del _asr; torch.cuda.empty_cache()
        print('tedlium chunks=%d chunk_sec=%.0f talks=%d' % (len(rows), a.chunk_sec, _tix + 1), flush=True)
        # Talk-level gold scoring keys on the global window index, so carry it through the filter
        # rather than reconstructing it from --n_train later: one dropped window shifts every
        # later window onto the wrong talk and the run still looks healthy.
        _keep = [i for i, (w, t) in enumerate(rows) if t and len(nz(t).split()) >= 3]
        if len(_keep) != len(rows):
            print('tedlium: row filter dropped %d of %d windows' % (len(rows) - len(_keep), len(rows)), flush=True)
        _meta = _keep[:]
        rows = [rows[i] for i in _keep]
        _talk_of = {g: _chunk_talk[g] for g in _meta}
    elif a.longform_sec > 0:
        # LibriSpeech parquet order is chapter-sequential, so consecutive utterances splice back into
        # the original continuous reading; the reference is their concatenated gold text.
        raw = load_ls((a.n_train + a.n_test + 4) * int(np.ceil(a.longform_sec / 6.0)))
        rows, cw, ct = [], [], []
        for w, t in raw:
            if not t or len(nz(t).split()) < 3: continue
            cw.append(np.asarray(w, np.float32)); ct.append(t)
            if sum(len(x) for x in cw) / 16000.0 >= a.longform_sec:
                rows.append((np.concatenate(cw), ' '.join(ct))); cw, ct = [], []
        print('longform: %d clips of ~%.0fs' % (len(rows), a.longform_sec), flush=True)
    else:
        rows = load_ls(a.n_train + a.n_test + 20)
        rows = [(np.asarray(w, np.float32), t) for w, t in rows if t and len(nz(t).split()) >= 3]
    train, test = rows[:a.n_train], rows[a.n_train:a.n_train + a.n_test]
    if a.bench != 'tedlium':
        _talk_of = {}; _meta = list(range(len(rows)))
    _test_gwin = _meta[a.n_train:a.n_train + a.n_test]
    if a.bench == 'tedlium' and _test_gwin:
        print('test windows %d..%d over talks %s'
              % (_test_gwin[0], _test_gwin[-1], sorted({_talk_of[g] for g in _test_gwin})), flush=True)

    def build(wav):
        msg = "<|audio_1|>\nTranscribe the audio verbatim. Output only the exact words spoken, no commentary."
        prompt = proc.tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        inp = proc(text=prompt, audios=[(wav, 16000)], return_tensors='pt')
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
    _last_full={}
    @torch.no_grad()
    def build_tf(wav, text):
        msg = "<|audio_1|>\nTranscribe the audio verbatim. Output only the exact words spoken, no commentary."
        prompt = proc.tokenizer.apply_chat_template([{"role":"user","content":msg},{"role":"assistant","content":text}], tokenize=False)
        inp = proc(text=prompt, audios=[(wav, 16000)], return_tensors='pt')
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
    @torch.no_grad()
    def enc_g_tf(wav, text, ntail):
        inp = build_tf(wav, text); ids = inp['input_ids'][0]
        ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        if len(ap) == 0: return None
        s, e = int(ap[0]), int(ap[-1]) + 1
        out = model(**inp, output_attentions=True, output_hidden_states=True, use_cache=False, return_dict=True)
        L = max(1, min(ntail, ids.shape[0]-e)); g = np.zeros(e - s)
        for att in out.attentions: g += att[0, :, -L:, s:e].sum(dim=(0, 1)).float().cpu().numpy()
        enc = out.hidden_states[0][0, s:e]
        del out; torch.cuda.empty_cache()
        return enc, g, s, e, ids
    @torch.no_grad()
    def enc_g(inp):
        ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        if len(ap) == 0: return None
        s, e = int(ap[0]), int(ap[-1]) + 1
        out = model(**inp, output_attentions=True, output_hidden_states=True, use_cache=False, return_dict=True)
        g = np.zeros(e - s); obs2 = np.zeros(e - s)
        _fr = slice(-min(a.g_last, max(1, ids.shape[0] - e)), None)   # FastV_N's trailing rows
        for l, att in enumerate(out.attentions):
            _tr = slice(s, e) if a.prior_target == 'audio' else slice(-a.g_last, None)
            v = att[0, :, _tr, s:e].sum(dim=(0, 1)).float().cpu().numpy(); g += v
            if l < 2: obs2 += v if a.fastv_rows == 'audio' else att[0, :, _fr, s:e].sum(dim=(0, 1)).float().cpu().numpy()
        enc = out.hidden_states[0][0, s:e]  # audio embeds (post-injection)
        _last_full['obs2']=obs2; _last_full['hr']=hr_full(e-s, s)
        return enc, g, s, e, ids
    eos = set(x for x in [proc.tokenizer.eos_token_id,
                          proc.tokenizer.convert_tokens_to_ids('<|end|>')] if x is not None and x >= 0)
    MX = a.max_new_tokens if a.max_new_tokens > 0 else (400 if a.longform_sec > 0 else 100)
    def mx_for(ref):
        """Per-clip generation cap = 2.2x the reference length, as --max_new_tokens documents.
        A flat cap lets Phi-4's repetition loops run long on short utterances. The cap is applied
        identically to every arm, full audio included, and matches the Qwen/Voxtral ASR harnesses."""
        if a.max_new_tokens > 0 or a.longform_sec > 0: return MX
        return min(150, max(30, int(2.2 * len(nz(ref or '').split()))))
    @torch.no_grad()
    def gen_full(inp, mx=None):
        # No input_mode here on purpose: this path passes real audio features, so Phi-4 selects
        # speech mode itself. (It IS required for the spliced-embeds forwards below, which pass
        # inputs_embeds only.)
        out = model.generate(**inp, max_new_tokens=(mx or MX), do_sample=False, num_beams=1)
        return clean(proc.tokenizer.decode(out[0][inp['input_ids'].shape[1]:], skip_special_tokens=True))
    _kv = {'ok': True}
    @torch.no_grad()
    def greedy_embeds(seq, mx=None):
        mx = mx or MX
        out_ids = []
        if _kv['ok']:
            # KV-cached decode: the uncached loop is O(mx) full-length prefills, unusable at long-form N.
            try:
                am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
                o = model(inputs_embeds=seq, attention_mask=am, use_cache=True, return_dict=True, input_mode=SPEECH)
                pkv, lg = o.past_key_values, o.logits[0, -1]
                for _ in range(mx):
                    nt = int(lg.argmax())
                    if nt in eos: break
                    out_ids.append(nt)
                    am = torch.cat([am, torch.ones(1, 1, dtype=torch.long, device=dev)], 1)
                    o = model(inputs_embeds=emb(torch.tensor([[nt]], device=dev)), attention_mask=am,
                              past_key_values=pkv, use_cache=True, return_dict=True, input_mode=SPEECH)
                    pkv, lg = o.past_key_values, o.logits[0, -1]
                return clean(proc.tokenizer.decode(out_ids, skip_special_tokens=True))
            except Exception as ex:
                _kv['ok'] = False; out_ids = []
                print('KV-cached decode unavailable (%s); falling back to uncached' % str(ex)[:70], flush=True)
        for _ in range(mx):
            am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
            lg = model(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True, input_mode=SPEECH).logits[0, -1]
            nt = int(lg.argmax())
            if nt in eos: break
            out_ids.append(nt)
            seq = torch.cat([seq, emb(torch.tensor([[nt]], device=dev))], 1)
        return clean(proc.tokenizer.decode(out_ids, skip_special_tokens=True))
    @torch.no_grad()
    def gen_cont(ids, sub, keep_rel, s, e, mx=None):
        """the cut at layer 2, continued: layers 0-1 see sub, and from layer 2 on only the
        prompt and sub[keep_rel] go on (position ids and lower-layer cache kept). The hooks tell the prefill
        from a decode step by its length, so the uncached fallback decode would break them: refuse it."""
        e0 = emb(ids); seq = torch.cat([e0[:s], sub.to(e0.dtype), e0[e:]], 0).unsqueeze(0); S_ = seq.shape[1]
        kp_ = list(range(s)) + [s + int(j) for j in np.sort(np.asarray(keep_rel))] + list(range(s + sub.shape[0], S_))
        hs_ = _rb_cont_hooks(_rb_get_core(model)[1], 2, S_, torch.tensor(kp_, device=dev, dtype=torch.long))
        try:
            assert _kv['ok'], 'continued cut needs the KV-cached decode'
            h_ = greedy_embeds(seq, mx)
            assert _kv['ok'], 'continued cut needs the KV-cached decode'
            return h_
        finally:
            for x_ in hs_: x_.remove()
    @torch.no_grad()
    def _rb_enc(wav):
        """the prompt and audio embeddings for a waveform, without enc_g's attention maps (which
        would also overwrite the full-N scores the FastV / HeadRouter arms read)."""
        inp = build(wav); ids = inp['input_ids'][0]; ap = (ids == audio_tok).nonzero(as_tuple=True)[0]
        s, e = int(ap[0]), int(ap[-1]) + 1
        out = model(**inp, output_hidden_states=True, use_cache=False, return_dict=True)
        return ids, s, e, out.hidden_states[0][0, s:e]
    @torch.no_grad()
    def gen_sel(ids, enc, sel, s, e, mx=None):
        e0 = emb(ids); seq = torch.cat([e0[:s], enc[np.sort(sel)].to(e0.dtype), e0[e:]], 0).unsqueeze(0)
        return greedy_embeds(seq, mx)

    def pr_(x):
        o=np.argsort(np.argsort(np.asarray(x,float))); return o/max(len(o)-1,1)
    @torch.no_grad()
    def obs_on(ids, enc, idx1, s, e):
        """Observed attention over a spliced shortlist sequence (deployable: prompt only)."""
        e0=emb(ids); seq=torch.cat([e0[:s], enc[np.sort(idx1)].to(e0.dtype), e0[e:]],0).unsqueeze(0)
        am=torch.ones(seq.shape[:2],dtype=torch.long,device=dev)
        out=model(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=True,
                  return_dict=True, input_mode=SPEECH)
        mK=len(idx1); H=out.attentions[0].shape[1]; cum=np.zeros((H,mK))
        for l in range(min(a.L,len(out.attentions))):
            _os = (slice(None, None) if a.obs_rows == 'all' else slice(s, s+mK) if a.obs_rows == 'shortlist'
                   else slice(-a.g_last, None))
            cum+=out.attentions[l][0,:,_os,s:s+mK].sum(dim=1).float().cpu().numpy()
        del out; torch.cuda.empty_cache()
        return pr_(cum.sum(0)), pr_(cum.mean(0)/(cum.std(0)+1e-8))

    # Stage-1 prior on Phi-4 embeds
    Xtr, ytr = [], []
    for wav, tx in train:
        try:
            if a.selfdistill:
                inp0 = build(wav); r0 = enc_g(inp0)
                if r0 is None: continue
                own = gen_full(inp0)
                ntail = max(8, len(proc.tokenizer(own)['input_ids']))
                r = enc_g_tf(wav, own, ntail)
            else:
                r = enc_g(build(wav))
            if r is None: continue
            enc, g, s, e, ids = r
            Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
        except Exception as ex: torch.cuda.empty_cache(); print("train err", str(ex)[:60], flush=True)
    if a.use_prior:
        w = np.load(os.path.expanduser(a.use_prior))
        print('prior: LOADED %s shape=%s (no in-run fit)' % (a.use_prior, w.shape), flush=True)
    else:
        w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr)); print("prior on", len(Xtr), flush=True)

    rhos = []; acc = {'full': []}; recs = []
    for _ti_, (wav, tx) in enumerate(test):
        try:
            inp = build(wav); r = enc_g(inp)
            if r is None: continue
            enc, g, s, e, ids = r; N = e - s
            _encnp = enc.float().cpu().numpy()
            sc = ridge_pred(w, _encnp); rhos.append(spearman(sc, g))
            _mx = mx_for(tx)
            fh = gen_full(inp, _mx); acc['full'].append(wer(tx, fh)); rec = {'ref': tx, 'full': fh}
            if os.environ.get('AA_RB_VALCONT'):   # keeping every token must match the spliced decode
                _hs_ = gen_sel(ids, enc, np.arange(N), s, e, _mx)
                print(f'[valcont] window N={N} keep-all==spliced {gen_cont(ids, enc, np.arange(N), s, e, _mx) == _hs_} '
                      f'spliced==full {_hs_ == fh}', flush=True)
            _gwin = _test_gwin[_ti_] if (a.bench == 'tedlium' and _ti_ < len(_test_gwin)) else None
            if _gwin is not None:
                rec['gwin'] = _gwin; rec['talk'] = _talk_of.get(_gwin)
                if a.all_windows: rec.update(win=_chunk_win[_gwin], N=int(N), sec=round(len(wav) / 16000, 2))
            METH=[m.strip() for m in a.methods.split(',') if m.strip()]
            _bt=(np.arange(N)*len(wav)/N).astype(int); _bt2=((np.arange(N)+1)*len(wav)/N).astype(int)
            rms_=np.array([float(np.sqrt(np.mean(np.asarray(wav)[x:y]**2)+1e-12)) for x,y in zip(_bt,_bt2)])
            mK=min(N,max(2,int(N*a.r1)))
            if a.s1_rule=='cov': idx1=np.array(sorted(_stratified(np.arange(N), sc, mK).tolist()))
            else:                idx1=np.array(sorted(np.argsort(sc)[-mK:].tolist()))
            obs=conf=hr_short=None
            if any(m in METH for m in ('s12','fastvS','s12_hrprec','fastvS_cont','s12_cont')):
                obs,conf = obs_on(ids, enc, idx1, s, e)
                # obs_on leaves the shortlist pass in the QKV hook, so this is the RoPE-free score
                # on the shortlist -- the same quantity asr_longform.py calls hr_short.
                hr_short = hr_full(mK, s)
            prk=pr_(sc[idx1])
            _divN = _diversity(_encnp)
            if 'mK' in METH:
                _hmk = gen_sel(ids, enc, idx1, s, e, _mx)
                acc.setdefault('mK', []).append(wer(tx, _hmk)); rec['mK'] = _hmk
            for k in keeps:
                K = max(1, int(N * k))
                sels={}
                _fk = set(a.first_keep_methods.split(',')) if (a.first_keep_methods and k == keeps[0]) else None
                _M = METH if _fk is None else [x for x in METH if x in _fk]
                # Expressions copied from asr_longform.py's selector block so every model in the
                # long-form table is compared under one implementation of each rule.
                if 's1' in _M: sels['s1']=np.argsort(sc)[-K:]
                if 's1_cov' in _M: sels['s1_cov']=_stratified(np.arange(N), sc, K)
                if 's1_covdiv' in _M: sels['s1_covdiv']=_stratified(np.arange(N), pr_(sc)+_divN, K)
                if 'dart' in _M: sels['dart']=_dart(_encnp, K)
                if 'random' in _M:
                    sels['random']=np.random.default_rng(1234 + (_gwin if _gwin is not None else _ti_)).permutation(N)[:K]
                if 'fastvS' in _M and obs is not None: sels['fastvS']=idx1[np.argsort(obs)[-K:]]
                if 's12' in _M and obs is not None: sels['s12']=idx1[np.argsort(conf*obs+(1-conf)*prk)[-K:]]
                if 's12_hrprec' in _M and hr_short is not None:
                    sels['s12_hrprec']=idx1[np.argsort(conf*pr_(hr_short)+(1-conf)*prk)[-K:]]
                if 'fastvN' in _M and _last_full.get('obs2') is not None: sels['fastvN']=np.argsort(_last_full['obs2'])[-K:]
                if 'headrouter' in _M and _last_full.get('hr') is not None: sels['headrouter']=np.argsort(_last_full['hr'])[-K:]
                if 'vad' in _M: sels['vad']=np.argsort(rms_)[-K:]
                if 'pool' in _M:
                    _b=np.array_split(np.arange(N), K)
                    _pe=torch.stack([enc[torch.tensor(bb,device=dev,dtype=torch.long)].mean(0)
                                     for bb in _b if len(bb)])
                    _e0=emb(ids)
                    _seq=torch.cat([_e0[:s], _pe.to(_e0.dtype), _e0[e:]],0).unsqueeze(0)
                    _hp=greedy_embeds(_seq, _mx)
                    acc.setdefault(f'pool_{k}',[]).append(wer(tx,_hp)); rec[f'pool_{k}']=_hp
                for mn,sel in sels.items():
                    rec.setdefault('K', {})[f'{mn}_{k}'] = int(len(sel))
                    h = gen_sel(ids, enc, sel, s, e, _mx)
                    acc.setdefault(f'{mn}_{k}',[]).append(wer(tx, h)); rec[f'{mn}_{k}'] = h
                # the same scores, cut at layer 2 and continued; the two-stage cut likewise
                _cont = {}
                if 'fastvN_cont' in _M and _last_full.get('obs2') is not None: _cont['fastvN_cont'] = (enc, np.argsort(_last_full['obs2'])[-K:])
                if 'headrouter_cont' in _M and _last_full.get('hr') is not None: _cont['headrouter_cont'] = (enc, np.argsort(_last_full['hr'])[-K:])
                if 'fastvS_cont' in _M and obs is not None: _cont['fastvS_cont'] = (enc[idx1], np.argsort(obs)[-K:])
                if 's12_cont' in _M and obs is not None: _cont['s12_cont'] = (enc[idx1], np.argsort(conf*obs+(1-conf)*prk)[-K:])
                for mn, (sub_, rel_) in _cont.items():
                    rec.setdefault('K', {})[f'{mn}_{k}'] = int(len(rel_))
                    h = gen_cont(ids, sub_, rel_, s, e, _mx)
                    acc.setdefault(f'{mn}_{k}',[]).append(wer(tx, h)); rec[f'{mn}_{k}'] = h
                if 'speed' in _M:   # the waveform sped up (pitch kept) to at most K tokens
                    _tgt = K; _f = max(1.0, N / K)
                    for _try in range(3):
                        _w2 = _rb_tsm(wav, _f) if _f > 1.0 else wav
                        ids2, s2, e2, enc2 = _rb_enc(_w2); _n2 = int(enc2.shape[0])
                        if _tgt - max(1, round(0.03 * _tgt)) <= _n2 <= _tgt or _f == 1.0: break   # within 3% below the target token count
                        _b = min(max((N / _f - _n2) / (1.0 - 1.0 / _f), -0.5 * _tgt), 0.5 * N)
                        _f = max(1.0, (N + _b) / (_tgt + _b))
                    _n2 = min(_n2, _tgt)
                    h = gen_sel(ids2, enc2, np.arange(_n2), s2, e2, _mx)
                    acc.setdefault(f'speed_{k}',[]).append(wer(tx, h)); rec[f'speed_{k}'] = h
                    rec.setdefault('rb_speed', {})[str(k)] = [int(N), int(K), int(N), int(_n2), round(float(_f), 4)]
                    del enc2
                if 'speed_tri' in _M:   # speed-up (f = min(1.5, N/K), not tuned), then s12_cont
                    _f3 = min(1.5, max(1.0, N / K))   # cap 1.5: speed-up at most 1.5x, the rest of the cut is left to Triage
                    _w3 = _rb_tsm(wav, _f3) if _f3 > 1.0 else wav
                    ids3, s3, e3, enc3 = _rb_enc(_w3); N3 = int(enc3.shape[0]); K3 = min(K, N3)
                    mK3 = min(N3, max(K3, max(2, int(N3 * a.r1))))
                    sc3 = ridge_pred(w, enc3.float().cpu().numpy())
                    idx3 = (np.array(sorted(_stratified(np.arange(N3), sc3, mK3).tolist())) if a.s1_rule == 'cov'
                            else np.array(sorted(np.argsort(sc3)[-mK3:].tolist())))
                    obs3, conf3 = obs_on(ids3, enc3, idx3, s3, e3)
                    h = gen_cont(ids3, enc3[idx3], np.argsort(conf3 * obs3 + (1 - conf3) * pr_(sc3[idx3]))[-K3:], s3, e3, _mx)
                    acc.setdefault(f'speed_tri_{k}',[]).append(wer(tx, h)); rec[f'speed_tri_{k}'] = h
                    rec.setdefault('rb_speed_tri', {})[str(k)] = [int(N), int(K), int(N3), int(mK3), int(K3), round(float(_f3), 4)]
                    del enc3
            recs.append(rec)
            print(f"  clip N={N} rho={rhos[-1]:.2f} full_wer={acc['full'][-1]:.2f}", flush=True)
            if len(recs) % 3 == 0:   # checkpoint: never lose a long run to a kill
                import json as _j
                _j.dump({'partial': True, 'n': len(recs), 'rho': float(np.mean(rhos)),
                         'wer': {key: (float(np.mean(v)) if v else None) for key, v in acc.items()}},
                        open(f"{a.outdir}/_partial_phi4{a.tag}.json", 'w'))
        except Exception as ex:
            # Keep the run going, but print where the error happened.
            import traceback as _tb
            torch.cuda.empty_cache()
            _t = _tb.format_exc().strip().split("\n")
            print("test err", str(ex)[:90], "|", " << ".join(x.strip()[:70] for x in _t[-4:-1]), flush=True)
    m = lambda v: float(np.mean(v)) if v else float('nan')
    med = lambda v: float(np.median(v)) if v else float('nan')
    frac_bad = lambda v: (float(np.mean([1.0 if z > 0.5 else 0.0 for z in v])) if v else float('nan'))
    import json
    bench = ('tedlium' if a.bench == 'tedlium' else
             ('librispeech_long_%ds' % int(a.longform_sec)) if a.longform_sec > 0 else 'librispeech')
    out = {'model': 'phi4', 'bench': bench, 'n': len(recs), 'rho': m(rhos), 'longform_sec': a.longform_sec,
           'selection_context': ('prompt_only_selfdistill' if a.selfdistill else 'prompt_only'),
           'r1': a.r1, 'L': a.L, 'max_new_tokens': MX, 'methods': a.methods, 's1_rule': a.s1_rule, 'use_prior': a.use_prior,
           'n_target': a.n_test, 'n_exact': (len(recs) == a.n_test),
           **({'INVALID_RAGGED_N': f'{len(recs)} of {a.n_test}'} if len(recs) != a.n_test else {}),
           'wer': {key: m(v) for key, v in acc.items()},
           # mean alone is not reportable here: Phi-4 produces occasional repetition runaways,
           # so also store the median and the fraction of clips above WER .5 per arm.
           'wer_median': {key: med(v) for key, v in acc.items()},
           'wer_frac_gt_half': {key: frac_bad(v) for key, v in acc.items()},
           'prior_target': a.prior_target, 'obs_rows': a.obs_rows, 'fastv_rows': a.fastv_rows,
           'keeps': keeps, 'recs': recs,
           'partial': False, 'rb': {'all_windows': a.all_windows, 'talks': _talk_list, 'prior_npy': a.use_prior,
                                    'first_keep_methods': a.first_keep_methods, 'n_windows': len(test)}}
    json.dump(out, open(f"{a.outdir}/phi4_asr_transfer{a.tag}.json", 'w'))
    print(f"\n==== Phi-4 LibriSpeech ASR transfer (n={len(recs)}) ====")
    print(f"cross-tower rho = {m(rhos):.3f}")
    print(f"full WER = {m(acc['full']):.3f}")
    for k in keeps:
        print("  keep %.2f (%.1fx): " % (k, 1/k)
              + " ".join("%s=%.3f" % (key.rsplit('_', 1)[0], m(v)) for key, v in acc.items()
                         if key.endswith('_%s' % k) and v))
    print("saved")

if __name__ == '__main__': main()
