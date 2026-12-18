"""Comprehensive ASR WER matrix (transcription baselines and FastV variants), one pass per clip.
Per clip, at each keep k, free-decode WER (verbatim prompt + chatter-trim + Whisper normalizer) for:
  full, pool (uniform avg-pool), true-g (oracle top-K by aggregate attention), Stage-1(mK) shortlist,
  Stage-1(K) prior top-K, VAD (top-K by RMS energy), Stage-1+2 (PREC),
  FastV-rule-on-shortlist (observed-only, fair), vanilla FastV (observed-only on full N).
Shares one full output_attentions forward (for g + full-N observed) and one shortlist forward (PREC).
arch-aware (--arch qwen2_5 = Qwen2.5-Omni 3B, qwen3 = Qwen3-Omni 30B, voxtral, phi4). Saves per-clip hyps.
Run: see README.md.
"""
import os, sys, json, math, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_FIRST_LINE = True   # False under --asr_prompt cookbook: keep the whole output
from model_loader import load_thinker
from asr_nll import load_ls, build_asr
from probe_learnability import ridge_fit, ridge_pred
import early_cut_validate as ECV
from whisper.normalizers import EnglishTextNormalizer
pr = ECV.pct_rank; nz = EnglishTextNormalizer()
M3B = os.environ.get("AA_M3B", "Qwen/Qwen2.5-Omni-3B")
M30B = os.environ.get("AA_M30B", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
MVOX = os.environ.get("AA_VOXTRAL", "mistralai/Voxtral-Mini-3B-2507")
MPHI = os.environ.get("AA_PHI4", "microsoft/Phi-4-multimodal-instruct")
HRCFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hr_cfg')
_HR = {}
def _softmax_rows(A): A=A-A.max(axis=1,keepdims=True); e=np.exp(A); return e/(e.sum(axis=1,keepdims=True)+1e-12)
def _dart(ef, K, npiv=8, seed=0, pivot='knorm'):
    """DART at the paper's defaults: 8 pivots by max K-norm (it reports that 20 or more pivots
    degrade the method toward importance-based selection)."""
    Nn=ef.shape[0]
    if K>=Nn: return np.arange(Nn)
    X=ef/(np.linalg.norm(ef,axis=1,keepdims=True)+1e-9)
    npiv=min(npiv, max(1, Nn//2))
    piv=(np.random.default_rng(seed).permutation(Nn)[:npiv] if pivot=='random'
         else np.argsort(np.abs(ef).sum(axis=1))[-npiv:])
    sim=(X@X[piv].T).max(axis=1); sim[piv]=-np.inf     # pivots are always kept
    return np.sort(np.argsort(sim)[:K])
def _stratified(idx1, score, K):
    """Best-scoring shortlist token in each of K equal time bins.

    DART wins the gentle 30B budgets while looking at no importance signal at all -- it keeps the
    tokens least similar to a few high-norm pivots, which spreads the budget over distinct acoustic
    content. The reading that predicts this is coverage: at a loose budget nothing about *which*
    tokens matter is decidable, and the only way to lose is to leave a stretch of audio with no
    surviving token to support its words. Attention-based ranking can do exactly that. This keeps
    our ranking but forbids the gaps, and adds no tuned constant.
    """
    m = len(idx1)
    if K >= m:
        return np.asarray(idx1)
    edges = np.linspace(0, m, K + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            out.append(int(idx1[a + int(np.argmax(score[a:b]))]))
    if len(out) < K:                      # bins collapse when K approaches m; fill by score
        used = set(out)
        for j in np.argsort(score)[::-1]:
            v = int(idx1[j])
            if v not in used:
                out.append(v); used.add(v)
            if len(out) == K:
                break
    return np.array(sorted(out))


def _mmr(score, X, K, lam=0.5):
    """Greedy maximal-marginal-relevance selection.

    DART measures duplication against a fixed set of 8 high-norm pivots, which is a cheap stand-in
    for the quantity that actually matters: how much a candidate repeats what has ALREADY been
    kept. This computes that directly -- pick the best-scoring token, then repeatedly the token
    maximising score - lam * (max cosine to anything selected so far). It costs O(KN) dot products
    on the encoder states and no thinker pass, so it stays a pre-thinker rule. lam is a genuine
    constant, unlike the percentile sums elsewhere; 0.5 is the midpoint and is not tuned.
    """
    n = len(score)
    if K >= n:
        return np.arange(n)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    sc = np.asarray(score, float).copy()
    first = int(np.argmax(sc))
    sel = [first]
    mx = Xn @ Xn[first]
    for _ in range(K - 1):
        cand = sc - lam * mx
        cand[sel] = -np.inf
        j = int(np.argmax(cand))
        sel.append(j)
        mx = np.maximum(mx, Xn @ Xn[j])
    return np.array(sorted(sel))


def _cascade(score, X, K, mult=2):
    """DART first as a coarse redundancy filter, then the prior picks within what survives.

    The reverse composition to s1_div's sum: instead of blending the two rankings, use duplication
    to define the candidate set and utility to choose inside it.
    """
    n = len(score)
    if K >= n:
        return np.arange(n)
    pool = _dart(X, min(n, K * mult))
    sub = np.asarray(score, float)[pool]
    return np.array(sorted(pool[np.argsort(sub)[-K:]]))


def _diversity_rel(ef_short, npiv=8):
    """Anti-redundancy signal *and* a reliability for it, built exactly as PREC builds its own.

    PREC weights the observed signal by conf = pctrank(mean/std across heads): it trusts the signal
    on tokens where the heads agree. A fixed share of the score for the diversity term would be the
    arbitrary constant PREC exists to avoid, so here the 8 pivots play the role the heads play: a
    token whose similarity is consistent across pivots has a redundancy judgement worth trusting,
    one whose pivots disagree does not.

    Returns (score, reliability), both percentile ranks over the shortlist.
    """
    m = ef_short.shape[0]
    X = ef_short / (np.linalg.norm(ef_short, axis=1, keepdims=True) + 1e-9)
    npiv = min(npiv, max(1, m // 2))
    piv = np.argsort(np.abs(ef_short).sum(axis=1))[-npiv:]
    S = X @ X[piv].T                     # [m, npiv] similarity to each pivot
    mu, sd = S.mean(axis=1), S.std(axis=1)
    mu[piv] = -np.inf                    # pivots are always kept, as in DART
    return pr(-mu), pr(mu / (sd + 1e-8))


def _diversity(ef_short, npiv=8):
    """DART's anti-redundancy signal, computed on the Stage-1 shortlist instead of all N.

    Returned as 'how unlike the pivots is this token', so larger is better and it can be added to a
    percentile-ranked importance score without a scale constant.
    """
    m = ef_short.shape[0]
    X = ef_short / (np.linalg.norm(ef_short, axis=1, keepdims=True) + 1e-9)
    npiv = min(npiv, max(1, m // 2))
    piv = np.argsort(np.abs(ef_short).sum(axis=1))[-npiv:]
    sim = (X @ X[piv].T).max(axis=1)
    sim[piv] = -np.inf                     # pivots are always kept, as in DART
    return pr(-sim)


FIXED_WINDOW_ARCHES = ('voxtral',)   # Whisper front end: always emits a full 30-s window
# Phi-4 is not padded. Both models emit 12.5 tokens/s, but Phi-4's conformer encoder emits N in
# proportion to duration (3.5 s -> 44, 14.2 s -> 178, 23.3 s -> 292), while Voxtral's Whisper
# front end pads every clip to 375. Treating an unpadded model as padded truncates real audio, so
# check N against duration before adding an architecture here.


def n_valid_tokens(N, wav, arch, sr=16000):
    """How many of the N audio tokens carry signal rather than window padding.

    Voxtral's Whisper front end pads every clip to a whole number of 30-s windows, so N is 375
    for *any* utterance under 30 s, while Qwen's and Phi-4's N track the true duration. That breaks
    time stratification specifically: `_stratified` spreads K bins over all N, so on a 3.5-s clip
    only 44/375 = 12% of the budget lands on speech and the rest is spent on silence. Plain top-K
    is unaffected because the prior simply scores the padding low. This is arithmetic, not an
    empirical claim -- and note the padded embeddings are NOT low-norm (433 vs 410 on the valid
    span), so "drop the quiet tokens" would not have found them.
    """
    if arch not in FIXED_WINDOW_ARCHES:
        return N
    dur = len(wav) / float(sr)
    rate = N / (30.0 * max(1, int(np.ceil(dur / 30.0))))     # tokens per second within a window
    return int(min(N, max(1, np.ceil(dur * rate))))


def _strat_valid(score, K, nv):
    """`_stratified` restricted to the first `nv` (non-padded) tokens.

    If the budget exceeds the valid span we keep all of it and spend the remainder on the
    highest-scoring padded tokens, so the arm still returns exactly K tokens.
    """
    nv = max(1, min(int(nv), len(score)))
    if K >= nv:
        rest = [int(i) for i in np.argsort(score)[::-1] if i >= nv][:K - nv]
        return np.array(sorted(list(range(nv)) + rest))
    return _stratified(np.arange(nv), score[:nv], K)


def _rand_sel(N, K, ref):
    import zlib
    return np.sort(np.random.default_rng(zlib.crc32(str(ref).encode()) & 0xffffffff)
                   .choice(N, size=K, replace=False))

def _rb_tsm(wav, rate):
    """The waveform sped up by `rate`, pitch kept (WSOLA, audiotsm; 32-ms frames at 16 kHz)."""
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    out = ArrayWriter(channels=1)
    wsola(channels=1, speed=float(rate), frame_length=512, synthesis_hop=256).run(
        ArrayReader(np.ascontiguousarray(np.asarray(wav, dtype=np.float32)[None, :])), out)
    return out.data[0].astype(np.float32)


def _rb_cont_hooks(layers, L, S, kp_t):
    """The cut at layer L, continued. Pre-hooks on layers[L:]: on the prefill of the
    S-token sequence they keep positions kp_t (the hidden states at layer L; the mask, position ids and
    embeddings and cache positions at every layer from L on), so survivors keep their position ids and
    the layers below L keep the full cache. On a decode step the shared causal mask is longer than these
    layers' cache; a single query needs no mask, so it is dropped there."""
    def hook(mod, args, kwargs, first):
        q = None
        for k_ in ('cache_position', 'position_ids'):
            if torch.is_tensor(kwargs.get(k_)):
                q = kwargs[k_].shape[-1]; break
        if q is None and isinstance(kwargs.get('position_embeddings'), tuple):
            q = kwargs['position_embeddings'][0].shape[-2]
        kw = dict(kwargs)
        if q == S:
            if kw.get('attention_mask') is None:
                raise RuntimeError('[rb_cont] prefill without a materialised causal mask (eager expected)')
            if first:
                if args:
                    args = (args[0].index_select(1, kp_t),) + tuple(args[1:])
                else:
                    kw['hidden_states'] = kw['hidden_states'].index_select(1, kp_t)
            for k_ in ('attention_mask', 'position_ids', 'text_position_ids', 'cache_position'):
                if torch.is_tensor(kw.get(k_)):
                    kw[k_] = ECV._slice_kwarg(k_, kw[k_], kp_t, S)
            if isinstance(kw.get('position_embeddings'), tuple):
                kw['position_embeddings'] = tuple(ECV._slice_posemb(x, kp_t, S) for x in kw['position_embeddings'])
            return args, kw
        if kw.get('attention_mask') is not None:
            kw['attention_mask'] = None
            return args, kw
        return None
    return [layers[l].register_forward_pre_hook(
                (lambda m_, a_, k_, _f=(l == L): hook(m_, a_, k_, _f)), with_kwargs=True)
            for l in range(L, len(layers))]


def _ref_key(ref, seen):
    """Per-clip identity for resume/merge.

    FLEURS reads the same sentence with several speakers, so reference text is NOT unique, and
    keying on the text alone would map several clips onto one in `--only` backfills and resume.
    Disambiguating by occurrence order gives a one-to-one mapping, and is stable because both
    sides walk the same ordered draw.
    """
    n = seen.get(ref, 0)
    seen[ref] = n + 1
    return (ref, n)

def _hr_score(N, s):   # HeadRouter no-RoPE importance over audio tokens s:s+N (cap from last fwd)
    cap=_HR['cap']; Q=cap['q'][0].float().cpu().numpy(); K=cap['k'][0].float().cpu().numpy()
    T=Q.shape[0]; e=s+N; Hq=_HR['Hq']; hd=_HR['hd']; grp=_HR['grp']
    Qh=Q.reshape(T,Hq,hd); Kh=K.reshape(T,_HR['Hkv'],hd); Qt=Qh[e:]; ph=np.zeros((Hq,N))
    for h in range(Hq):
        A=(Qt[:,h,:]@Kh[s:e,h//grp,:].T)/math.sqrt(hd); ph[h]=_softmax_rows(A).mean(axis=0)
    sel=1.0-(-(ph*np.log(ph+1e-12)).sum(1))/math.log(max(N,2)); spread=float(sel.std())
    cen=_HR['centers']; sig=_HR['sigma']; pn=_HR['pnames']
    lo=np.array([-(spread-float(cen[n]))**2/(2*sig**2) for n in pn]); al=np.exp(lo-lo.max()); al/=al.sum()
    wv=sum(al[i]*_HR['prof'][pn[i]] for i in range(len(pn))); wv=wv/(wv.sum()+1e-12)
    return (wv[:,None]*ph).sum(0)
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
       "perceiving auditory and visual inputs, as well as generating text and speech.")
INSTR = "Transcribe the audio verbatim. Output only the exact words spoken, no commentary."
LANG_NAME = {'en_us': 'English', 'de_de': 'German', 'es_419': 'Spanish', 'fr_fr': 'French',
             'cmn_hans_cn': 'Chinese'}


def instr_for(lang):
    """Name the target language. A bare transcribe instruction makes Qwen translate ~34% of
    non-English FLEURS clips into English (measured), and a translated hypothesis scores
    WER 1.4-1.9 regardless of compression -- constant noise that hides selector differences."""
    # An English instruction naming the target language stops translation but does NOT stop
    # conversational answering: on FLEURS zh, 69% of full-audio hypotheses came back as chat
    # ("嗯,你这说法不太对呢...") rather than a transcript, with median CER .81. A native-language
    # instruction is the obvious thing to try; AA_NATIVE_INSTR=1 switches it on.
    if os.environ.get('AA_NATIVE_INSTR') and lang and lang.startswith('cmn'):
        return "请逐字转写这段音频。只输出说话人说出的原话，用简体中文书写。不要翻译，不要添加任何解释或评论。"
    ln = LANG_NAME.get(lang)
    if not ln or ln == 'English':
        return INSTR
    return (f"Transcribe the audio verbatim in {ln}. Output only the exact words spoken, "
            f"written in {ln}. Do not translate. No commentary.")

CHAT_MARKS = ("i'm not sure", "i don't know", "the audio you provided", "sorry", "as an ai",
              "it seems", "i cannot", "i can't", "we could", "you should", "could you",
              "here is the transcript", "transcript:", "the speaker")


def looks_chat(h):
    """Did the model ANSWER the audio instead of transcribing it?

    On LibriSpeech this hits ~10% of clips, and because those score WER 1.5-2.0 the five worst
    clips carry 68% of the total error -- the mean then ranks prompt-following, not compression.
    We report it as its own number instead of letting it sit inside the WER.
    """
    t = (h or '').strip().lower()
    return any(t.startswith(m) or m in t[:60] for m in CHAT_MARKS)


def clean(h):
    h = h or ''
    if not _FIRST_LINE:   # cookbook: whole output, whitespace-normalised
        return ' '.join(h.replace('<|im_end|>', ' ').split())
    for m in ['\nHuman', 'Human:', '\nHum', '\n\n', '<|im_end|>', 'Assistant:']:
        i = h.find(m)
        if i >= 0: h = h[:i]
    return h.split('\n')[0].strip()
def wer(ref, hyp, lang=None):
    """Word error rate, or CHARACTER error rate for Chinese.

    Chinese is written without spaces, so splitting on whitespace yields one 'word' per
    utterance and a word-level rate that is ~1.0 for any imperfect hypothesis. Qwen reports
    FLEURS zh as a character rate; we match that so our number is comparable to theirs.
    """
    if lang == 'cmn_hans_cn':
        r = [c for c in nz(ref) if not c.isspace()]
        h = [c for c in nz(clean(hyp)) if not c.isspace()]
    else:
        r, h = nz(ref).split(), nz(clean(hyp)).split()
    if not r: return 0.0
    d = np.zeros((len(r)+1, len(h)+1), int); d[:,0]=np.arange(len(r)+1); d[0,:]=np.arange(len(h)+1)
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return d[len(r),len(h)]/len(r)

def _rb_all_rows(bench):
    """Every clip of the split as (wav, text, lang, key), in file order."""
    import glob as _g, io as _io, pyarrow.parquet as _pq, soundfile as _sf
    from data_mmsu import _resample as _rs
    out = []
    if bench == 'librispeech':
        for f in sorted(_g.glob(os.path.join(os.environ.get('AA_LS', './audio_attn/data/benchmarks/librispeech/clean/test'), '*.parquet'))):   # AA_LS default as in asr_nll.py
            t = _pq.read_table(f, columns=['audio', 'text', 'id']).to_pydict()
            for au, tx, i in zip(t['audio'], t['text'], t['id']):
                w_, sr_ = _sf.read(_io.BytesIO(au['bytes'])); w_ = np.asarray(w_, np.float32)
                if w_.ndim > 1: w_ = w_.mean(1)
                out.append((_rs(w_, sr_), tx, 'en_us', str(i)))
    elif bench == 'fleurs':
        fl = os.environ.get('AA_FLEURS')
        for lg in [x for x in os.environ.get('AA_FLEURS_LANGS', 'en_us').split(',') if x]:
            for f in sorted(_g.glob(f'{fl}/parquet-data/{lg}/test-*.parquet')):
                t = _pq.read_table(f, columns=['id', 'audio', 'transcription']).to_pydict()
                for r_, (i, au, tx) in enumerate(zip(t['id'], t['audio'], t['transcription'])):
                    w_, sr_ = _sf.read(_io.BytesIO(au['bytes'])); w_ = np.asarray(w_, np.float32)
                    if w_.ndim > 1: w_ = w_.mean(1)
                    out.append((_rs(w_, sr_), tx, lg, f"{lg}:{r_}:{i}:{au.get('path')}"))
    else:
        raise ValueError(bench)
    return out


def load_bench(bench, n):
    # Rows are (wav, text, lang). This file has its own loader, so patching the one in
    # msweep_ablation_asr left LibriSpeech returning 2-tuples and the caller unpacking 3.
    if bench == 'librispeech': return [(w, t, 'en_us') for (w, t) in load_ls(n)]
    if bench == 'fleurs':
        from msweep_ablation_asr import load_bench as lb
        return lb('fleurs', n)
    raise ValueError(bench)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', default='librispeech'); p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--prior_target', default='audio', choices=['g','audio'])
    p.add_argument('--obs_rows', default='all', choices=['last8','text','all'])
    p.add_argument('--tag', default=None); p.add_argument('--n_train', type=int, default=40)
    p.add_argument('--n_test', type=int, default=30); p.add_argument('--r1', type=float, default=0.85)
    p.add_argument('--keeps', default='0.65,0.5,0.35'); p.add_argument('--g_last', type=int, default=8)
    p.add_argument('--min_sec', type=float, default=5.0); p.add_argument('--max_sec', type=float, default=0)
    p.add_argument('--cut_L', type=int, default=2,
                   help='thinker layers Stage-2 observes before cutting (deployed: 2). '
                        'The depth curves predict deeper does not help on ASR.')
    p.add_argument('--outdir', default=os.environ.get('RESULTS_DIR', './audio_attn/results'))
    p.add_argument('--universal_prior', default='')
    p.add_argument('--rand_only', action='store_true')
    # By default Stage-1 ranks by predicted utility alone. DART's duplication criterion is
    # computable from the same frozen encoder states, with no thinker pass, so --s1_rule div can
    # apply it to the shortlist every later stage inherits.
    p.add_argument('--s1_div', action='store_true',
                   help='alias for --s1_rule div')
    # Stage-1 hands its mK shortlist to Stage-2, so a rule that changes the ranking has to be
    # available for the shortlist, not only as a final N->K arm: otherwise Stage-2 inherits the
    # unchanged candidate pool and the gain is capped at what a one-shot cut can do.
    p.add_argument('--s1_rule', default='', choices=('', 'none', 'div', 'cov', 'covdiv'),
                   help='rule used to build the Stage-1 shortlist mK')
    p.add_argument('--selection_context',
                   choices=('teacher_forced_gold', 'prompt_only', 'prompt_only_selfdistill'),
                   default='prompt_only_selfdistill',
                   help='prompt_only is deployable: selection sees only the actual prefill prompt; '
                        'prompt_only_selfdistill additionally trains Stage-1 on the model own full-audio transcript; '
                        'teacher_forced_gold reads the reference transcript')
    p.add_argument('--deploy_max_new_tokens', type=int, default=100,
                   help='fixed generation cap for prompt_only evaluation (must not depend on reference length)')
    p.add_argument('--prior_npy', default='', help='fixed Stage-1 prior ([w;b] float32); no local fit')
    p.add_argument('--asr_prompt', default='harness', choices=('harness', 'cookbook'))
    p.add_argument('--all_clips', action='store_true', help='every clip of the split, no filter')
    p.add_argument('--shard', default='', help='i/k')
    p.add_argument('--min_tok', type=int, default=16, help='release skips N<16')
    p.add_argument('--cons_only', default='', help='comma list of arms; at the first --keeps value only (the conservative budget), decode just these arms (full audio is always decoded); later keeps run every requested arm')
    p.add_argument('--only', default='', help='comma list of per-keep methods to free-decode (skip gen for the rest, keep existing on merge). e.g. headrouter,dart,stage12hr. "full" always decoded as reference.')
    a = p.parse_args(); dev='cuda'
    global SYS, INSTR, _FIRST_LINE
    if a.only and 'headrouter' in a.only.split(',') and not os.path.isdir(HRCFG):
        raise SystemExit('headrouter requested but hr_cfg/ is missing at ' + HRCFG)
    if a.asr_prompt == 'cookbook':
        SYS = 'You are a speech recognition model.'
        INSTR = 'Transcribe the English audio into text without any punctuation marks.'
        _FIRST_LINE = False
    print(f'prompt={a.asr_prompt} prior_npy={a.prior_npy or "local fit"} '
          f'all_clips={a.all_clips} shard={a.shard or "-"} min_tok={a.min_tok}', flush=True)
    keeps=[float(x) for x in a.keeps.split(',')]
    only_set = set(a.only.split(',')) if a.only else None
    want = lambda m: only_set is None or m in only_set
    model = {'qwen3': M30B, 'voxtral': MVOX, 'phi4': MPHI}.get(a.arch, M3B)
    tag = a.tag or f"{a.bench}_{a.arch}"
    if a.shard: tag += '_s%sof%s' % tuple(a.shard.split('/'))
    ms = a.max_sec if a.max_sec>0 else None
    proc, thinker, audio_tok = load_thinker(model, a.arch, dev, attn='eager'); emb=thinker.get_input_embeddings()
    # HeadRouter setup (optional): needs hr_cfg/ with routing.json + {semantic,uniform,acoustic}.json
    _core0, _layers0, _n0, _l0 = ECV.get_core(thinker)
    # Phi-4 fuses Q/K/V into one projection, so there is nothing to hook per-projection: the setup
    # below is skipped, and the fused-qkv block after it sets HeadRouter up from that projection.
    _no_qk_hooks = not (hasattr(_layers0[0].self_attn, 'q_proj')
                        and hasattr(_layers0[0].self_attn, 'k_proj'))
    if _no_qk_hooks:
        print(f'NOTE: {a.arch} attention has no separate q_proj/k_proj; per-projection hooks skipped.',
              flush=True)
    if os.path.isdir(HRCFG) and not _no_qk_hooks:
        _core, layers, _norm, _lmh = ECV.get_core(thinker)
        _R = json.load(open(os.path.join(HRCFG, 'routing.json')))
        HLi = min(1, len(layers)-1); qpj = layers[HLi].self_attn.q_proj; kpj = layers[HLi].self_attn.k_proj   # HeadRouter probe on LM layer 1 (below the layer-2 cut)
        Dq = qpj.out_features; Dk = kpj.out_features; hd = getattr(thinker.config, 'head_dim', None)
        if not hd:
            for c in [thinker.config] + [getattr(thinker.config, x) for x in dir(thinker.config) if x.endswith('config')]:
                nh = getattr(c, 'num_attention_heads', None)
                if nh and Dq % nh == 0: hd = Dq // nh; break
        hd = hd or 128   # 128 if the config gives no head size
        _HR.update(cap={}, Hq=Dq//hd, Hkv=Dk//hd, hd=hd, grp=max(1,(Dq//hd)//max(1,Dk//hd)),
                   centers=_R['centers'], sigma=float(_R['sigma']), pnames=['semantic','uniform','acoustic'],
                   prof={n: np.array(json.load(open(os.path.join(HRCFG, f'{n}.json')))['weights'], float) for n in ['semantic','uniform','acoustic']})
        if any(len(v) != _HR['Hq'] for v in _HR['prof'].values()):   # profiles are 3B-specific (16 heads)
            print(f"WARN: HR profile dim != Hq={_HR['Hq']}; falling back to UNIFORM head weights (no-RoPE probe only)", flush=True)
            _HR['prof'] = {n: np.ones(_HR['Hq'])/_HR['Hq'] for n in _HR['pnames']}
        qpj.register_forward_hook(lambda m,i,o: _HR['cap'].__setitem__('q', o.detach()))
        kpj.register_forward_hook(lambda m,i,o: _HR['cap'].__setitem__('k', o.detach()))
        print(f'HeadRouter enabled: HL={HLi} Hq={_HR["Hq"]} Hkv={_HR["Hkv"]} hd={hd}', flush=True)
    # Phi-4 fuses Q/K/V into one `qkv_proj`. Slice its output ([Q | K | V]) instead of hooking
    # separate projections. The Qwen-3B head profiles do not fit its 24 heads, so the head weights are
    # uniform -- the same fallback the 30B and Voxtral take above. The per-layer _CAPS / _HRQ arms stay off.
    _fused_qkv = _no_qk_hooks and hasattr(_layers0[0].self_attn, 'qkv_proj')
    if os.path.isdir(HRCFG) and _fused_qkv:
        _Rf = json.load(open(os.path.join(HRCFG, 'routing.json')))
        HLi = min(1, len(_layers0) - 1); _cf = thinker.config
        _nh = _cf.num_attention_heads; _nkv = getattr(_cf, 'num_key_value_heads', None) or _nh
        _hdf = getattr(_cf, 'head_dim', None) or _cf.hidden_size // _nh
        _Dqf, _Dkf = _nh * _hdf, _nkv * _hdf
        _qkv = _layers0[HLi].self_attn.qkv_proj
        _of = getattr(getattr(_qkv, 'base_layer', _qkv), 'out_features', None)
        assert _of in (None, _Dqf + 2 * _Dkf), (_of, _Dqf, _Dkf)
        _HR.update(cap={}, Hq=_nh, Hkv=_nkv, hd=_hdf, grp=max(1, _nh // max(1, _nkv)),
                   centers=_Rf['centers'], sigma=float(_Rf['sigma']), pnames=['semantic', 'uniform', 'acoustic'],
                   prof={n: np.ones(_nh) / _nh for n in ['semantic', 'uniform', 'acoustic']})
        def _qkv_hook(m, i, o, _Dq=_Dqf, _Dk=_Dkf):
            _HR['cap']['q'] = o[..., :_Dq].detach(); _HR['cap']['k'] = o[..., _Dq:_Dq + _Dk].detach()
        _qkv.register_forward_hook(_qkv_hook)
        print(f'HeadRouter enabled (fused qkv_proj, uniform head weights): HL={HLi} Hq={_nh} '
              f'Hkv={_nkv} hd={_hdf} out={_of}', flush=True)
    # Load enough RAW clips that exactly n_test survive the duration/transcript filter AND the
    # per-clip failures inside the eval loop: a reserve is loaded and the loop stops at exactly n_test.
    test_keys = None
    if a.all_clips:
        rows_k = _rb_all_rows(a.bench)
        if not rows_k:
            raise SystemExit(f'--all_clips: no clips found for --bench {a.bench} '
                             '(check AA_LS, or AA_FLEURS and AA_FLEURS_LANGS)')
        split_size = len(rows_k)
        if a.shard:
            _i, _k = map(int, a.shard.split('/')); rows_k = rows_k[_i::_k]
        train = []
        test = [(w_, t_, l_) for (w_, t_, l_, _) in rows_k]
        test_keys = [k_ for (_, _, _, k_) in rows_k]
        if os.environ.get('AA_RB_IDS'):   # calibration draws: only the listed clip keys, in the listed order
            _want = json.load(open(os.environ['AA_RB_IDS'])); _pos = {k_: i_ for i_, k_ in enumerate(test_keys)}
            _sel = [_pos[k_] for k_ in _want if k_ in _pos]
            test = [test[i_] for i_ in _sel]; test_keys = [test_keys[i_] for i_ in _sel]
            print(f'AA_RB_IDS: {len(test)} of {len(_want)} listed clips found', flush=True)
        a.n_test = len(test); a.n_train = 0
        print(f'all_clips: split {split_size} clips, this run scores {a.n_test}', flush=True)
    _need = a.n_train + a.n_test
    _mult, rows = 2, []
    while _mult <= 16 and not a.all_clips:
        raw = load_bench(a.bench, int(_need * _mult) + 80)
        rows = [(w,t,lg) for (w,t,lg) in raw if len(w)/16000>=a.min_sec and t and len(nz(t).split())>=3]
        if len(rows) >= _need + max(30, a.n_test // 4): break
        _mult *= 2
    for _k in keeps:
        if a.r1 <= _k:
            raise SystemExit(
                f'[ops] r1={a.r1} <= keep={_k}: shortlist smaller than the final budget. '
                f'Stage-2 would return the whole shortlist and the cell would report {1/_k:.2f}x '
                f'while actually running at {1/a.r1:.2f}x. The calibration rule is r2 < r1 < 1.')
    if not a.all_clips:
        train, test = rows[:a.n_train], rows[a.n_train:]
    if len(test) < a.n_test:
        raise SystemExit(f"{tag}: only {len(test)} eval clips pass the filter, need {a.n_test} "
                         f"(raw pool exhausted at {_mult}x) -- do not report a ragged n")
    print(f"{tag}: train={len(train)} eval_target={a.n_test} reserve={len(test)}", flush=True)
    if a.asr_prompt == 'cookbook':   # the cookbook instruction is English-only
        _non_en = sorted({r_[2] for r_ in train + test if r_[2] and r_[2] != 'en_us'})
        if _non_en:
            raise SystemExit(f'--asr_prompt cookbook is English-only; got languages {_non_en}. '
                             'Use --asr_prompt harness for non-English clips.')

    _enc_memo = {}
    def enc_of(inp):
        ids=inp['input_ids'][0]; ap=(ids==audio_tok).nonzero(as_tuple=True)[0]; s,e=int(ap[0]),int(ap[-1])+1
        if a.arch=='phi4':
            # Phi-4 has no standalone audio-embedding call, so this costs a full forward with all
            # hidden states, and `enc_of` is called two or three times per item on the same
            # prompt. Memoise on the token ids so each prompt pays for one forward.
            import hashlib as _hl
            _key = _hl.md5(ids.detach().cpu().numpy().tobytes()).hexdigest()
            _hit = _enc_memo.get(_key)
            if _hit is None:
                with torch.no_grad():
                    _hit = thinker(**inp, output_hidden_states=True, use_cache=False,
                                   return_dict=True).hidden_states[0][0]
                _enc_memo.clear()          # one clip at a time; never grow
                _enc_memo[_key] = _hit
            return ids,s,e,_hit[s:e]
        enc=thinker.get_audio_features(inp['input_features'], feature_attention_mask=inp.get('feature_attention_mask'))
        return ids,s,e,enc
    def gpass(wav,tx,context=None,lang=None):
        context = context or a.selection_context
        if context.startswith('prompt_only'):
            inp=build_prompt(wav,lang); ids,s,e,enc=enc_of(inp)
            Lgt=min(a.g_last, max(1, ids.shape[0]-e))
        else:
            inp,Lgt=build_asr(proc,wav,tx,dev,arch=a.arch,max_sec=ms); ids,s,e,enc=enc_of(inp)
        out=thinker(**inp,output_attentions=True,use_cache=False,return_dict=True)
        g=torch.zeros(e-s,device=dev); obs2=torch.zeros(e-s,device=dev)
        obs2a=torch.zeros(e-s,device=dev)   # FastV over ALL query rows (its paper's own wording)
        # Stage-1's self-distillation target uses the same query rows as the deployed MCQ path
        # (audio->audio, query-agnostic). Reading it from the trailing prompt rows would weaken the
        # prior and make the comparison against fastvN_all unfair, since that baseline reads ALL rows.
        for l,att in enumerate(out.attentions):
            a_=att[0,:,-Lgt:,s:e].sum(dim=(0,1)).float()
            g += att[0,:,s:e,s:e].sum(dim=(0,1)).float() if a.prior_target=='audio' else a_
            if l < a.cut_L:   # FastV observes the same layers Stage 2 cuts at
                obs2+=a_
                obs2a+=att[0,:,:,s:e].sum(dim=(0,1)).float()
        hr_full = _hr_score(e-s, s) if _HR else None   # de-biased obs over full N (cap from this fwd)
        return g.cpu().numpy(), obs2.cpu().numpy(), enc, ids, s, e, Lgt, hr_full, obs2a.cpu().numpy()
    @torch.no_grad()
    def build_prompt(wav, lang=None):
        if a.arch=='phi4':
            # Phi-4 marks the audio slot with <|audio_1|> and takes (wav, sr) tuples.
            _msg=('<|audio_1|>\n'+instr_for(lang))
            _text=proc.tokenizer.apply_chat_template([{"role":"user","content":_msg}],
                                                     tokenize=False, add_generation_prompt=True)
            inp=proc(text=_text, audios=[(wav,16000)], return_tensors='pt')
            return {k:(v.to(dev) if torch.is_tensor(v) else v) for k,v in inp.items()}
        if a.arch=='voxtral':
            import tempfile, shutil, soundfile as _sf
            _d=tempfile.mkdtemp(); _fn=os.path.join(_d,'a.wav'); _sf.write(_fn, wav, 16000)
            _conv=[{"role":"user","content":[{"type":"audio","path":_fn},
                                             {"type":"text","text":instr_for(lang)}]}]
            inp=proc.apply_chat_template(_conv, return_tensors='pt')
            shutil.rmtree(_d, ignore_errors=True)   # the processor has read the file
            tmp={}
            for k,v in inp.items():
                if torch.is_tensor(v):
                    v=v.to(dev)
                    if k=='input_features': v=v.to(torch.bfloat16)
                tmp[k]=v
            return tmp
        conv=[{"role":"system","content":[{"type":"text","text":SYS}]},
              {"role":"user","content":[{"type":"audio","audio":wav},{"type":"text","text":instr_for(lang)}]}]
        text=proc.apply_chat_template(conv,add_generation_prompt=True,tokenize=False)
        inp=proc(text=text,audio=[wav],sampling_rate=16000,return_tensors='pt',
                 truncation=(ms is not None), max_length=(int(ms*16000) if ms else None), return_attention_mask=True) \
            if a.arch=='qwen3' else proc(text=text,audio=[wav],sampling_rate=16000,return_tensors='pt')
        tmp={}
        for k,v in inp.items():
            if torch.is_tensor(v):
                v=v.to(dev)
                if k=='input_features' and a.arch=='qwen3': v=v.to(torch.bfloat16)
            tmp[k]=v
        return tmp
    @torch.no_grad()
    def gen(inp0, ids0, s0, e0, enc0, sub_embed, mx):
        # sub_embed: [K, D] tensor of audio-token embeds to splice
        e0v=emb(ids0); seq=torch.cat([e0v[:s0], sub_embed, e0v[e0:]],0).unsqueeze(0)
        am=torch.ones(seq.shape[:2],dtype=torch.long,device=dev)
        # Terminate on the chat-template end token. Without it generation runs to max_new_tokens
        # and continues into an invented dialogue; clean() trims that, but the wasted tokens also
        # let the model drift off the transcript before the first newline.
        # `<|im_end|>` is the Qwen chat-template terminator. Voxtral's tekken tokenizer does not
        # know it as a single piece and raises ("Expected to decode 1 token, got 6") rather than
        # returning None, so ask, survive the answer, and always keep the tokenizer's own EOS.
        # End-of-TURN markers only: `<|endoftext|>` is a document terminator and would change
        # Qwen's stop set from [151645] to [151645, 151643]. It is reachable here only when it IS
        # the tokenizer's eos, which the fallback below already covers.
        _EOT_TOKENS = ('<|im_end|>', '<|end|>')
        def _eos_ids():
            # Ask for every end-of-turn marker the tokenizer actually knows, not just Qwen's.
            # Phi-4 ends a turn with <|end|> (200020), and `convert_tokens_to_ids('<|im_end|>')`
            # returns the unknown-token id there, so without <|end|> generation would never stop
            # early: slower, and insertions inflate the WER.
            tk = proc.tokenizer
            out, unk = [], getattr(tk, 'unk_token_id', None)
            for s in _EOT_TOKENS:
                try:
                    t = tk.convert_tokens_to_ids(s)
                except Exception:
                    continue
                if (isinstance(t, int) and t >= 0 and t != unk
                        and tk.convert_ids_to_tokens(t) == s and t not in out):
                    out.append(t)
            if tk.eos_token_id is not None and tk.eos_token_id not in out:
                out.append(tk.eos_token_id)
            return out or None
        _eos = _eos_ids()
        out=thinker.generate(inputs_embeds=seq,attention_mask=am,max_new_tokens=mx,do_sample=False,
                             num_beams=1,eos_token_id=_eos)
        return clean(proc.tokenizer.decode(out[0],skip_special_tokens=True))

    _rb_layers = ECV.get_core(thinker)[1]
    if a.only and any(x.startswith('headrouter') for x in a.only.split(',')) and not _HR:
        raise SystemExit('a headrouter arm was requested but HeadRouter is not set up')
    _rb_nvt = lambda n, w: n_valid_tokens(n, w, a.arch)   # Voxtral: speech tokens, not window padding
    def gen_cont(inp0, ids0, s0, e0, enc0, sub_embed, keep_rel, mx):
        """gen() with the cut at layer cut_L, continued: the layers below cut_L see
        [prefix; sub_embed; suffix], and from cut_L on only the prompt and sub_embed[keep_rel] go on."""
        n_ = sub_embed.shape[0]; S_ = s0 + n_ + (ids0.shape[0] - e0)
        kp_ = list(range(s0)) + [s0 + int(j) for j in np.sort(np.asarray(keep_rel))] + list(range(s0 + n_, S_))
        hs_ = _rb_cont_hooks(_rb_layers, a.cut_L, S_, torch.tensor(kp_, device=dev, dtype=torch.long))
        try:
            return gen(inp0, ids0, s0, e0, enc0, sub_embed, mx)
        finally:
            for h_ in hs_: h_.remove()
    _rb_last = {}
    if os.environ.get('AA_RB_VALCONT'):
        _og = thinker.generate
        def _gen_rec(*a_, **k_):
            o_ = _og(*a_, **k_); _rb_last['ids'] = o_; return o_
        thinker.generate = _gen_rec
    @torch.no_grad()
    def _rb_valcont(inp0, ids0, s0, e0, enc0, N, fh, score, mx):
        """AA_RB_VALCONT: three checks of gen_cont on one clip. Keeping every token reproduces
        gen(); the first token matches ECV.replay_from_L (the MCQ harness's continuation); and the cached
        decode matches one uncached forward over the generated text under the same cut."""
        hk = gen_cont(inp0, ids0, s0, e0, enc0, enc0, np.arange(N), mx)
        rel = np.argsort(score)[-max(1, int(N * 0.35)):]
        gen_cont(inp0, ids0, s0, e0, enc0, enc0, rel, mx); y = _rb_last['ids'][0].to(dev)
        e0v = emb(ids0); seq = torch.cat([e0v[:s0], enc0, e0v[e0:]], 0).unsqueeze(0); S_ = seq.shape[1]
        kp_ = list(range(s0)) + [s0 + int(j) for j in np.sort(rel)] + list(range(s0 + N, S_))
        with ECV.LayerCapture(_rb_layers) as lc:
            thinker(inputs_embeds=seq, attention_mask=torch.ones(seq.shape[:2], dtype=torch.long, device=dev), use_cache=False)
        _c, _ly, _nm, _lh = ECV.get_core(thinker)
        lg = ECV.replay_from_L(_ly, _nm, _lh, lc.cap[a.cut_L][0], lc.cap[a.cut_L][1], a.cut_L, kp_, S_, 1)[-1]
        first_ok = int(lg.argmax()) == int(y[0]); del lc
        T_ = int(y.shape[0])
        seq2 = torch.cat([seq[0], emb(y[:-1])], 0).unsqueeze(0); S2 = seq2.shape[1]
        hs_ = _rb_cont_hooks(_rb_layers, a.cut_L, S2, torch.tensor(kp_ + list(range(S_, S2)), device=dev, dtype=torch.long))
        try:
            lo = thinker(inputs_embeds=seq2, attention_mask=torch.ones(seq2.shape[:2], dtype=torch.long, device=dev), use_cache=False).logits[0]
        finally:
            for h_ in hs_: h_.remove()
        lt = lo[-T_:].float(); pm = lt.argmax(-1); agree = float((pm == y).float().mean())
        # a mismatch is a near-tie if the uncached forward barely prefers its own token over the cached one
        gap = [round(float(lt[i, pm[i]] - lt[i, y[i]]), 3) for i in range(T_) if int(pm[i]) != int(y[i])]
        print(f'[valcont] N={N} K={len(rel)} keep-all==gen {hk == fh}  first==replay {first_ok}  '
              f'cached==uncached {agree:.3f} (T={T_}) mismatch logit gaps {gap}', flush=True)
        return hk == fh, first_ok, agree
    _rb_nval = [0]
    if a.rand_only:
        rng=np.random.default_rng(0)
        accr={'full':[]}; [accr.setdefault('random_%s'%k,[]) for k in keeps]
        nrec=0
        for ti,(wav,tx,lang) in enumerate(test):
            try:
                inp0=build_prompt(wav,lang); ids0,s0,e0,enc0=enc_of(inp0); N=e0-s0
                if N<16: continue   # too few audio tokens to cut; same floor as --min_tok's default
                mx=min(150,max(30,int(2*len(nz(tx).split())+10)))
                fh=gen(inp0,ids0,s0,e0,enc0,enc0,mx); accr['full'].append(wer(tx, fh, lang))
                for k in keeps:
                    K=max(1,int(N*k)); ix=np.sort(rng.choice(N,size=K,replace=False))
                    sub=enc0.index_select(0,torch.tensor(ix,device=dev,dtype=torch.long))
                    h=gen(inp0,ids0,s0,e0,enc0,sub,mx); accr['random_%s'%k].append(wer(tx, h, lang))
                nrec+=1
                if (ti+1)%10==0: print('  rnd %d/%d N=%d'%(ti+1,len(test),N),flush=True)
            except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print('OOM',ti,flush=True)
            except Exception as ex: torch.cuda.empty_cache(); print('err',str(ex)[:80],flush=True)
        mm=lambda v: float(np.mean(v)) if v else float('nan')
        out={'tag':tag,'bench':a.bench,'arch':a.arch,'keeps':keeps,'n':nrec,'wer':{key:mm(v) for key,v in accr.items()}}
        json.dump(out,open('%s/asr_full_matrix_%s_rnd.json'%(a.outdir,tag),'w'))
        print('saved rnd', {key:round(mm(v),3) for key,v in accr.items()}); return

    Xtr,ytr=[],[]
    for wav,tx,lang in ([] if a.prior_npy else train):
        try:
            target_text = tx
            target_context = None
            if a.selection_context == 'prompt_only_selfdistill':
                inp0=build_prompt(wav,lang); ids0,s0,e0,enc0=enc_of(inp0)
                target_text=gen(inp0,ids0,s0,e0,enc0,enc0,a.deploy_max_new_tokens)
                target_context='teacher_forced_gold'
            g,_,enc,_,_,_,_,_,_=gpass(wav,target_text,target_context,lang)
            Xtr.append(enc.float().cpu().numpy()); ytr.append((g-g.mean())/(g.std()+1e-6))
        except Exception as ex: torch.cuda.empty_cache(); print("train err",str(ex)[:50],flush=True)
    if a.prior_npy:
        w=torch.tensor(np.load(a.prior_npy), dtype=torch.float32)
        import hashlib as _hl
        _prior_sha1=_hl.sha1(open(a.prior_npy,'rb').read()).hexdigest()
        print('fixed prior', a.prior_npy, 'dim', tuple(w.shape), 'sha1', _prior_sha1[:12], flush=True)
    else:
        _prior_sha1=None
        w=ridge_fit(np.concatenate(Xtr),np.concatenate(ytr)); print("prior on",len(Xtr),flush=True)
    wU=np.load(a.universal_prior) if a.universal_prior else None
    if wU is not None: print("loaded universal prior",a.universal_prior,flush=True)

    METHODS=['pool','trueg','vad','random','s1','s1_div','s1_mmr','s1_cov','s1_casc','s1_covdiv','s12','s12_cov','s12_div','s12_div2','s12_div3','s12_orth','s12_orth1','s12_rforth','fastvS','fastvN','fastvN_all','dart','dart_rand']+(['headrouter','stage12hr','s12_hrprec','s12_hrprec_cov','s12_rfdiv'] if _HR else [])  # per-keep; plus full, mK
    acc={'full':[], 'mK':[]}; [acc.setdefault(f'{m}_{k}',[]) for m in METHODS for k in keeps]
    recs=[]; rhos=[]
    # Reuse, do not re-decode. With --only, any clip whose stored record already holds every
    # requested key is taken from disk, so adding one arm or extending n decodes only what is missing.
    _prev_by_ref = {}
    if only_set:
        _ckp = "%s/_partial_%s_%s.json" % (a.outdir, tag, a.only.replace(',', '-'))
        if os.path.exists(_ckp):
            try:
                _ps = {}
                for _r in json.load(open(_ckp)).get('hyps', []):
                    if _r.get('ref'): _prev_by_ref[_ref_key(_r.get('ref'), _ps)] = _r
                print(f'[resume] {len(_prev_by_ref)} clips from partial {_ckp}', flush=True)
            except Exception as _pe: print('[resume] partial unreadable', str(_pe)[:60], flush=True)
        _pfn = f"{a.outdir}/asr_full_matrix_{tag}.json"
        if os.path.exists(_pfn):
            try:
                _pseen = {}
                _prev_by_ref = {_ref_key(r.get('ref'), _pseen): r
                                for r in json.load(open(_pfn)).get('hyps', []) if r.get('ref')}
                print(f"[resume] {len(_prev_by_ref)} clips already on disk in {_pfn}", flush=True)
            except Exception as _pe:
                print("[resume] could not read previous file:", str(_pe)[:70], flush=True)
    _req_keys = set() if os.environ.get('AA_RB_SKIP_FULL') else {'full'}   # extra passes skip full
    for _m in (only_set or ()):
        if _m in ('full', 'mK'):
            _req_keys.add(_m)
        else:
            _req_keys |= {f'{_m}_{_k}' for _k in keeps}
    _reused = 0; _rseen = {}

    for ti,(wav,tx,lang) in enumerate(test):
        _pv = _prev_by_ref.get(_ref_key(tx, _rseen))
        if _pv is not None and _req_keys.issubset(set(_pv.get('hyps', {}))):
            recs.append(_pv); _reused += 1
            for _kk, _hh in _pv['hyps'].items():          # keep the summary WER over all clips
                if _kk in _req_keys:
                    acc.setdefault(_kk, []).append(wer(_pv.get('ref',''), _hh, _pv.get('lang')))
            if _reused % 25 == 0: print(f"  [resume] reused {_reused}", flush=True)
            if len(recs) >= a.n_test: break
            continue
        if len(recs) >= a.n_test: break      # stop at exactly the requested n, using the reserve
        try:
            g,obs2full,enc,ids,s,e,Lgt,hr_full,obs2all=gpass(wav,tx,lang=lang); N=e-s
            if N<a.min_tok: print(f'  [skip] clip {ti} has N={N} audio tokens', flush=True); continue
            inp0=build_prompt(wav,lang); ids0,s0,e0,enc0=enc_of(inp0)
            if enc0.shape[0]!=N:  # truncation mismatch guard
                N=min(N,enc0.shape[0]); enc=enc0[:N]; g=g[:N]; obs2full=obs2full[:N]
                obs2all=obs2all[:N] if obs2all is not None else None
                if hr_full is not None: hr_full=hr_full[:N]
            mx=a.deploy_max_new_tokens if a.selection_context.startswith('prompt_only') else min(150,max(30,int(2*len(nz(tx).split())+10)))
            sc=ridge_pred(w, enc0.float().cpu().numpy())
            # Record Spearman(prior, g) per clip, so the prior's rho can be compared across model families.
            try:
                _rk = lambda v: np.argsort(np.argsort(np.asarray(v, float)))
                _rho = float(np.corrcoef(_rk(sc), _rk(g))[0, 1])
                if _rho == _rho: rhos.append(_rho)
            except Exception: pass
            enc0_np = enc0.float().cpu().numpy()   # for DART redundancy over full N
            # Voxtral pads every clip to whole 30-s windows. With AA_RB_REALTOK every selector picks only
            # among the NV tokens of the real audio, and K and mK count only those tokens (NV = N otherwise).
            NV = n_valid_tokens(N, wav, a.arch) if os.environ.get('AA_RB_REALTOK') else N
            # per-token RMS (over the NV tokens, which span the real duration)
            bt=(np.arange(NV)*len(wav)/NV).astype(int); bt2=((np.arange(NV)+1)*len(wav)/NV).astype(int)
            rms=np.array([float(np.sqrt(np.mean(wav[x:y]**2)+1e-12)) for x,y in zip(bt,bt2)])
            _divN = _diversity(enc0_np)                      # DART's signal over the full N
            mK=min(NV,max(2,int(NV*a.r1)))
            _rule = a.s1_rule or ('div' if a.s1_div else 'none')
            # The SHORTLIST is built here, on its own path -- fixing only the final-cut selectors
            # left Stage-2 reading a shortlist spread over Voxtral's 30-s padded window, which is
            # why s12 read .287 WER against .064 for the Stage-1 cut alone at the same budget.
            _nv1 = n_valid_tokens(N, wav, a.arch)
            if _rule == 'div':
                idx1 = np.argsort(pr(sc) + _divN)[-mK:]
            elif _rule == 'cov':
                idx1 = _strat_valid(sc, mK, _nv1)
            elif _rule == 'covdiv':
                idx1 = _strat_valid(pr(sc) + _divN, mK, _nv1)
            else:
                idx1 = np.argsort(sc[:NV])[-mK:]
            idx1 = np.array(sorted(np.asarray(idx1).tolist())); rp = pr(sc[idx1])
            # observed on shortlist (PREC + fastv-on-shortlist)
            e0v=emb(ids); seqm=torch.cat([e0v[:s],enc[idx1],e0v[e:]],0).unsqueeze(0)
            amm=torch.ones(seqm.shape[:2],dtype=torch.long,device=dev)
            with torch.no_grad():
                outm=thinker(inputs_embeds=seqm,attention_mask=amm,use_cache=False,output_attentions=True,return_dict=True)
            # Stage-2 must read the same query rows the strongest baseline reads (fastvN_all
            # uses every row). Restricting our observation to the trailing rows while the
            # baseline sees all of them is a handicap, not a design choice.
            _qr = slice(None,None) if a.obs_rows=='all' else (slice(s+mK,None) if a.obs_rows=='text' else slice(-Lgt,None))
            cum=np.sum([outm.attentions[l][0,:,_qr,s:s+mK].sum(dim=1).float().cpu().numpy() for l in range(a.cut_L)],axis=0)
            obsS=pr(cum.sum(0)); conf=pr(cum.mean(0)/(cum.std(0)+1e-8))
            hr_short = _hr_score(mK, s) if _HR else None   # de-biased obs over the S1 shortlist (cap from outm)
            # universal-prior variant: deploy the pooled prior (loaded) as Stage-1 for s12_U
            idx1U=obsSU=confU=rpU=None
            if wU is not None and want('s12_U'):
                scU=ridge_pred(wU, enc0.float().cpu().numpy())
                idx1U=np.array(sorted(np.argsort(scU)[-mK:].tolist())); rpU=pr(scU[idx1U])
                seqU=torch.cat([e0v[:s],enc[idx1U],e0v[e:]],0).unsqueeze(0); amU=torch.ones(seqU.shape[:2],dtype=torch.long,device=dev)
                with torch.no_grad():
                    outU=thinker(inputs_embeds=seqU,attention_mask=amU,use_cache=False,output_attentions=True,return_dict=True)
                cumU=np.sum([outU.attentions[l][0,:,_qr,s:s+mK].sum(dim=1).float().cpu().numpy() for l in range(a.cut_L)],axis=0)
                obsSU=pr(cumU.sum(0)); confU=pr(cumU.mean(0)/(cumU.std(0)+1e-8))
            def E(idx): return enc0.index_select(0, torch.tensor(np.sort(idx),device=dev,dtype=torch.long))
            def poolE(K):
                grp=np.array_split(np.arange(NV),K); return torch.stack([enc0[gi].mean(0) for gi in grp if len(gi)]).to(enc0.dtype)
            rec={'ref':tx,'lang':lang,'hyps':{},'key':(test_keys[ti] if test_keys else None),'N':int(N),'NV':int(NV)}
            if os.environ.get('AA_RB_SKIP_FULL'):   # an extra pass: full audio is in the main run's file
                fh = None
            else:
                fh=gen(inp0,ids0,s0,e0,enc0,enc0,mx); rec['hyps']['full']=fh; acc['full'].append(wer(tx, fh, lang))  # reference: always
            rec['chat_full']=looks_chat(fh) if fh is not None else None
            if os.environ.get('AA_RB_VALCONT'):
                _rb_valcont(inp0, ids0, s0, e0, enc0, N, fh, obs2full, mx); _rb_nval[0] += 1
                if _rb_nval[0] >= int(os.environ['AA_RB_VALCONT']): break
                continue
            if want('mK'):
                hmk=gen(inp0,ids0,s0,e0,enc0,E(idx1),mx); rec['hyps']['mK']=hmk; acc['mK'].append(wer(tx, hmk, lang))
            # audio-only baselines at the SAME shortlist budget mK (N->mK, fair vs S1 shortlist)
            if want('pool') and not os.environ.get('AA_RB_SKIP_MK'):
                hpmk=gen(inp0,ids0,s0,e0,enc0,poolE(mK),mx); rec['hyps']['pool_mK']=hpmk; acc.setdefault('pool_mK',[]).append(wer(tx, hpmk, lang))
            if want('vad') and not os.environ.get('AA_RB_SKIP_MK'):
                svmk=np.argsort(rms)[-mK:]; hvmk=gen(inp0,ids0,s0,e0,enc0,E(svmk),mx); rec['hyps']['vad_mK']=hvmk; acc.setdefault('vad_mK',[]).append(wer(tx, hvmk, lang))
            _prec = conf*obsS+(1-conf)*rp
            _div = _diversity(enc0_np[idx1])
            _dsc, _dcf = _diversity_rel(enc0_np[idx1])
            # PREC weights the observation by how much the heads AGREE, which is a
            # within-signal reliability. It never asks whether that agreement is telling us
            # anything the prior did not already say. On ASR the two signals overlap far
            # more than on MCQ (rho .49 LibriSpeech, .58 FLEURS), so a confident observation
            # can be spending the fusion's weight on information already in hand.
            # Residualising the observation on the prior leaves exactly the part that is new.
            # (prec_orth in msweep_ablation.py is the MCQ counterpart.)
            _vp = float(np.var(rp))
            if _vp < 1e-12:
                _rsd = obsS
            else:
                _bb = float(np.cov(rp, obsS, bias=True)[0, 1] / _vp)
                _rsd = pr(obsS - (_bb*rp + float(obsS.mean() - _bb*rp.mean())))
            if _HR:
                _hrs = pr(hr_short)
                _bh = float(np.cov(rp, _hrs, bias=True)[0, 1] / _vp) if _vp >= 1e-12 else 0.0
                _rsdh = pr(_hrs - (_bh*rp + float(_hrs.mean() - _bh*rp.mean()))) if _vp >= 1e-12 else _hrs
            for k in keeps:
                K=max(1,int(NV*k))
                _nv=n_valid_tokens(N, wav, a.arch)
                sel={'trueg':np.argsort(g)[-K:], 'vad':np.argsort(rms)[-K:], 's1':np.argsort(sc[:NV])[-K:], 's1_div':np.argsort(pr(sc) + _divN)[-K:],
                     's1_mmr':_mmr(pr(sc), enc0_np, K),
                     's1_cov':_strat_valid(sc, K, _nv),
                     # The two winning variants change different things: s1_div changes what
                     # the score is, s1_cov changes how the score is spent. Composing them
                     # uses the better score inside each time bin. They may also be
                     # redundant -- spreading over time already spreads over content -- which
                     # is how coverage and RoPE-debiasing failed to compose in Stage-2.
                     's1_covdiv':_strat_valid(pr(sc) + _divN, K, _nv),
                     's1_casc':_cascade(sc, enc0_np, K),
                     's12':idx1[np.argsort(_prec)[-K:]], 'fastvS':idx1[np.argsort(obsS)[-K:]],
                     's12_cov':_stratified(idx1, _prec, K),
                     's12_div':idx1[np.argsort(pr(_prec) + _div)[-K:]],
                     # PREC already adapts the observed-vs-prior split per token through
                     # conf. Adding diversity *outside* that sum gives it half the weight
                     # everywhere and drowns the adaptation. Diversity is computed from the
                     # encoder states alone, so it belongs on the query-agnostic side of the
                     # split, next to the prior -- then it recedes wherever the heads agree
                     # and the observed signal is trusted.
                     's12_div2':idx1[np.argsort(conf*obsS + (1-conf)*0.5*(rp + _div))[-K:]],
                     's12_orth':idx1[np.argsort(conf*_rsd + (1-conf)*rp)[-K:]],
                     's12_orth1':idx1[np.argsort(rp + _rsd)[-K:]],
                     # Three signals, each weighted by its own reliability, with the prior
                     # as the fallback used to the extent that neither other signal is
                     # trusted. At _dcf=0 this reduces exactly to PREC, so it adds a signal
                     # without adding a constant.
                     's12_div3':idx1[np.argsort(
                         (conf*obsS + _dcf*_dsc + (1-conf)*(1-_dcf)*rp)
                         / (conf + _dcf + (1-conf)*(1-_dcf) + 1e-9))[-K:]],
                     'fastvN':np.argsort(obs2full[:NV])[-K:], 'dart':_dart(enc0_np[:NV], K),
                     'random':_rand_sel(NV, K, tx),
                     'dart_rand':_dart(enc0_np, K, pivot='random'),
                     # FastV's own prose says "average attention received from all other tokens";
                     # the widely used reading is the last row. We report both.
                     'fastvN_all':np.argsort(obs2all[:NV])[-K:] if obs2all is not None else np.argsort(obs2full[:NV])[-K:]}
                if _HR:
                    sel['headrouter']=np.argsort(hr_full[:NV])[-K:]            # full-N de-biased obs (no-RoPE HeadRouter)
                    sel['stage12hr']=idx1[np.argsort(hr_short)[-K:]]      # S1 shortlist + de-biased obs S2
                    _hrprec = conf*pr(hr_short)+(1-conf)*rp
                    sel['s12_hrprec']=idx1[np.argsort(_hrprec)[-K:]]  # PREC on HR-debiased obs + prior fallback
                    # same score, but forbidden from leaving a stretch of audio unsupported
                    sel['s12_hrprec_cov']=_stratified(idx1, _hrprec, K)
                    # Our best base (position-corrected observation) with the diversity term
                    # placed where PREC's own adaptation can still act on it -- inside the
                    # query-agnostic branch, beside the prior. Coverage failed to compose
                    # with the debiased observation because both correct the same positional
                    # defect; diversity is a third signal and has no such overlap.
                    sel['s12_rforth']=idx1[np.argsort(conf*_rsdh + (1-conf)*rp)[-K:]]
                    sel['s12_rfdiv']=idx1[np.argsort(
                        conf*pr(hr_short) + (1-conf)*0.5*(rp + _div))[-K:]]
                if wU is not None and want('s12_U'): sel['s12_U']=idx1U[np.argsort(confU*obsSU+(1-confU)*rpU)[-K:]]
                _co = set(a.cons_only.split(',')) if (a.cons_only and k == keeps[0]) else None
                sel={mm:ix for mm,ix in sel.items() if want(mm) and ix is not None and (_co is None or mm in _co)}
                for m,ix in sel.items():
                    h=gen(inp0,ids0,s0,e0,enc0,E(ix),mx); rec['hyps'][f'{m}_{k}']=h; acc.setdefault(f'{m}_{k}',[]).append(wer(tx, h, lang))
                # the same scores, cut at layer cut_L and continued (FastV's and HeadRouter's
                # own semantics), and the two-stage cut of the shortlist continued the same way
                _cont = {}
                if want('fastvN_cont'): _cont['fastvN_cont'] = (enc0, np.argsort(obs2full[:NV])[-K:])
                if want('headrouter_cont') and hr_full is not None: _cont['headrouter_cont'] = (enc0, np.argsort(hr_full[:NV])[-K:])
                if want('fastvS_cont'): _cont['fastvS_cont'] = (E(idx1), np.argsort(obsS)[-K:])
                if want('s12_cont'): _cont['s12_cont'] = (E(idx1), np.argsort(_prec)[-K:])
                for m, (sub_, rel_) in _cont.items():
                    if _co is not None and m not in _co: continue
                    h=gen_cont(inp0,ids0,s0,e0,enc0,sub_,rel_,mx); rec['hyps'][f'{m}_{k}']=h; acc.setdefault(f'{m}_{k}',[]).append(wer(tx, h, lang))
                # the waveform sped up (pitch kept) until the encoder emits at most K tokens
                if want('speed') and (_co is None or 'speed' in _co):
                    _nv = _rb_nvt(N, wav); _tgt = min(_nv, K); _f = max(1.0, _nv / K)
                    for _try in range(3):
                        _w2 = _rb_tsm(wav, _f) if _f > 1.0 else wav
                        inp2 = build_prompt(_w2, lang); ids2, s2, e2, enc2 = enc_of(inp2)
                        _n2 = _rb_nvt(enc2.shape[0], _w2)
                        if _tgt - max(1, round(0.03 * _tgt)) <= _n2 <= _tgt or _f == 1.0:   # tolerance: 3% below target; f = 1: nothing to speed up
                            break
                        # the encoder's count is affine in duration, n = (nv + b) / f - b: solve b, aim again
                        _b = min(max((_nv / _f - _n2) / (1.0 - 1.0 / _f), -0.5 * _tgt), 0.5 * _nv)
                        _f = max(1.0, (_nv + _b) / (_tgt + _b))
                    _n2 = min(_n2, _tgt)
                    h=gen(inp2,ids2,s2,e2,enc2,enc2[:_n2],mx); rec['hyps'][f'speed_{k}']=h; acc.setdefault(f'speed_{k}',[]).append(wer(tx, h, lang))
                    rec.setdefault('rb_speed', {})[str(k)] = [int(N), int(K), int(_nv), int(_n2), round(float(_f), 4)]
                    del inp2, enc2
                if 'speed_tri' in (only_set or ()) and (_co is None or 'speed_tri' in _co):
                    _nv3 = _rb_nvt(N, wav); _f3 = min(1.5, max(1.0, _nv3 / K))   # cap 1.5: speed-up at most 1.5x, the rest of the cut is left to Triage
                    _w3 = _rb_tsm(wav, _f3) if _f3 > 1.0 else wav
                    inp3 = build_prompt(_w3, lang); ids3, s3, e3, enc3 = enc_of(inp3); N3 = min(e3 - s3, int(enc3.shape[0]))
                    NV3 = n_valid_tokens(N3, _w3, a.arch) if os.environ.get('AA_RB_REALTOK') else N3
                    K3 = min(K, NV3); mK3 = min(NV3, max(K3, max(2, int(NV3 * a.r1))))
                    sc3 = ridge_pred(w, enc3.float().cpu().numpy()); _nv31 = n_valid_tokens(N3, _w3, a.arch)
                    _d3 = _diversity(enc3.float().cpu().numpy()) if _rule in ('div', 'covdiv') else None
                    idx3 = (np.argsort(pr(sc3) + _d3)[-mK3:] if _rule == 'div' else
                            _strat_valid(sc3, mK3, _nv31) if _rule == 'cov' else
                            _strat_valid(pr(sc3) + _d3, mK3, _nv31) if _rule == 'covdiv' else
                            np.argsort(sc3)[-mK3:])
                    idx3 = np.array(sorted(np.asarray(idx3).tolist())); rp3 = pr(sc3[idx3])
                    e3v = emb(ids3); seq3 = torch.cat([e3v[:s3], enc3[idx3], e3v[e3:]], 0).unsqueeze(0)
                    with torch.no_grad():
                        out3 = thinker(inputs_embeds=seq3, attention_mask=torch.ones(seq3.shape[:2], dtype=torch.long, device=dev),
                                       use_cache=False, output_attentions=True, return_dict=True)
                    _Lgt3 = min(a.g_last, max(1, ids3.shape[0] - e3))
                    _qr3 = slice(None, None) if a.obs_rows == 'all' else (slice(s3 + mK3, None) if a.obs_rows == 'text' else slice(-_Lgt3, None))
                    cum3 = np.sum([out3.attentions[l][0, :, _qr3, s3:s3 + mK3].sum(dim=1).float().cpu().numpy() for l in range(a.cut_L)], axis=0)
                    obs3 = pr(cum3.sum(0)); conf3 = pr(cum3.mean(0) / (cum3.std(0) + 1e-8)); del out3
                    sub3 = enc3.index_select(0, torch.tensor(idx3, device=dev, dtype=torch.long))
                    h = gen_cont(inp3, ids3, s3, e3, enc3, sub3, np.argsort(conf3 * obs3 + (1 - conf3) * rp3)[-K3:], mx)
                    rec['hyps'][f'speed_tri_{k}'] = h; acc.setdefault(f'speed_tri_{k}', []).append(wer(tx, h, lang))
                    rec.setdefault('rb_speed_tri', {})[str(k)] = [int(N), int(K), int(_nv3), int(N3), int(mK3), int(K3), round(float(_f3), 4)]
                    del inp3, enc3, sub3
                if want('pool') and (_co is None or 'pool' in _co):
                    hp=gen(inp0,ids0,s0,e0,enc0,poolE(K),mx); rec['hyps'][f'pool_{k}']=hp; acc[f'pool_{k}'].append(wer(tx, hp, lang))
            recs.append(rec)
            if (ti+1)%5==0: print(f"  {ti+1}/{len(test)} N={N}",flush=True)
            if len(recs)%10==0:   # CHECKPOINT: never lose a long run to a walltime kill
                try:
                    mm=lambda v: float(np.mean(v)) if v else float('nan')
                    ck={'tag':tag,'bench':a.bench,'arch':a.arch,'partial':True,'n_done':len(recs),
                        'only':(sorted(only_set) if only_set else None),'keeps':keeps,'r1':a.r1,'cut_L':a.cut_L,
                        'selection_context':a.selection_context,
                        'wer':{k:mm(v) for k,v in acc.items() if v},'hyps':recs}
                    ckfn="%s/_partial_%s_%s.json"%(a.outdir,tag,(a.only.replace(',','-') if a.only else 'all'))
                    json.dump(ck,open(ckfn,'w')); print(f"  [checkpoint {len(recs)} -> {ckfn}]",flush=True)
                except Exception as _ce: print("  [checkpoint failed]",str(_ce)[:60],flush=True)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print("OOM",ti,flush=True)
        except Exception as ex: torch.cuda.empty_cache(); print("err",str(ex)[:90],flush=True)
    m=lambda v: float(np.mean(v)) if v else float('nan')
    werd={key:m(v) for key,v in acc.items()}   # NB: local name != global wer() function (scoping)
    werd={k:v for k,v in werd.items() if not (isinstance(v,float) and v!=v)}  # drop nan (methods not computed under --only)
    fn=f"{a.outdir}/asr_full_matrix_{tag}.json"; hyps=recs; out_n=len(recs)
    basem=lambda k: k.rsplit('_',1)[0] if ('_' in k and k not in ('full','mK')) else k
    if only_set and os.path.exists(fn):   # merge: keep ALL existing columns as-is, ADD only the newly-requested methods (same clips, by ref)
        prev=json.load(open(fn)); pw=dict(prev.get('wer',{}))
        newkeys=[k for k in werd if basem(k) in only_set]     # e.g. headrouter_0.65, dart_0.35, ... (NOT full/mK/baselines)
        for k in newkeys: pw[k]=werd[k]
        werd=pw
        ph=prev.get('hyps',[]); _mseen={}
        byref={_ref_key(r.get('ref'), _mseen):r for r in ph}; matched=0; _cseen={}
        for r in recs:                    # align by transcript (robust to any skipped clip / ordering)
            pr_=byref.get(_ref_key(r['ref'], _cseen))
            if pr_ is not None:
                h=pr_.setdefault('hyps',{})
                for hk,hv in r['hyps'].items():
                    if basem(hk) in only_set: h[hk]=hv      # only add new-method hyps; keep existing full/baseline text
                matched+=1
        # Clips absent from the previous file are NEW, not stale: extending n (100 -> 150) decodes
        # them, and they are appended to the merge.
        _aseen={}
        _added_recs=[r for r in recs if _ref_key(r.get('ref'), _aseen) not in byref]
        hyps=ph+_added_recs; out_n=len(hyps)
        print(f"merged --only={sorted(only_set)}: matched {matched}/{len(recs)} recs into {len(ph)} existing "
              f"(prev_n={prev.get('n')}); added {len(newkeys)} keys and {len(_added_recs)} new clips -> n={out_n}",flush=True)
    # Three numbers per cell instead of one. The mean alone is dominated by a handful of
    # chat-mode clips; the median is robust to them, and the clean-subset mean is computed on a
    # FIXED set of clips (those the full-audio arm transcribed), so every arm is scored on the
    # same items and compression-induced drift stays visible in chat_rate.
    def _stats(key):
        vals, med, chat, clean_vals = [], None, 0, []
        keep_ix = [i for i, r in enumerate(recs) if not r.get('chat_full')]
        for i, r in enumerate(recs):
            h = r['hyps'].get(key)
            if h is None: continue
            w_ = wer(r['ref'], h, r.get('lang'))
            vals.append(w_); chat += int(looks_chat(h))
            if i in keep_ix: clean_vals.append(w_)
        if not vals: return None
        return {'mean': float(np.mean(vals)), 'median': float(np.median(vals)),
                'chat_rate': chat / len(vals), 'mean_clean': float(np.mean(clean_vals)) if clean_vals else None,
                'n': len(vals), 'n_clean': len(clean_vals)}
    werstats = {k: _stats(k) for k in (recs[0]['hyps'].keys() if recs else [])}
    _rb={'prior_npy':os.path.basename(a.prior_npy),'prior_sha1':_prior_sha1,'asr_prompt':a.asr_prompt,'all_clips':a.all_clips,
         'shard':a.shard,'min_tok':a.min_tok,'deploy_max_new_tokens':a.deploy_max_new_tokens,
         'split_size':(split_size if a.all_clips else None),'AA_LS':(os.path.join(*os.path.normpath(os.environ['AA_LS']).split(os.sep)[-2:]) if os.environ.get('AA_LS') else None)}   # last two path parts only (anonymous)
    out={'rb':_rb,'tag':tag,'bench':a.bench,'arch':a.arch,'r1':a.r1,'cut_L':a.cut_L,'keeps':keeps,'n':out_n,'n_new':len(recs),
         'n_target':a.n_test, 'n_exact':(len(recs)==a.n_test),
         # fingerprint of the actual references scored, so a file whose meta and contents disagree
         # (e.g. two jobs sharing an --out tag) cannot go unnoticed.
         'ref_sha1': __import__('hashlib').sha1('|'.join(r.get('ref','') for r in recs).encode()).hexdigest()[:12],
         'ref_first': (recs[0].get('ref','')[:60] if recs else None),
         'wer_stats':werstats,
         'test_rho':(float(np.mean(rhos)) if rhos else None),
         'prior_target':a.prior_target, 'obs_rows':getattr(a,'obs_rows',None), 's1_div':a.s1_div, 's1_rule':(a.s1_rule or ('div' if a.s1_div else 'none')),
         'selection_context':a.selection_context,
         'only':(sorted(only_set) if only_set else None),'wer':werd,'hyps':hyps}
    if len(recs) != a.n_test:
        out['INVALID_RAGGED_N'] = f'{len(recs)} of {a.n_test} requested'
        print(f'WARNING: ragged eval set {len(recs)}/{a.n_test} -- flagged INVALID', flush=True)
    json.dump(out,open(fn,'w'))
    print(f"\n==== {tag} WER (n={len(recs)}) ====")
    print("%-14s %7s %7s %7s %7s" % ('arm', 'mean', 'median', 'clean', 'chat%'))
    for k, v in sorted((werstats or {}).items()):
        if v:
            print("%-14s %7.3f %7.3f %7s %6.0f%%" % (
                k, v['mean'], v['median'],
                ('%.3f' % v['mean_clean']) if v['mean_clean'] is not None else '-',
                100 * v['chat_rate']))
    extra=['dart']+(['headrouter','stage12hr'] if _HR else [])
    print(f"  {'keep':>6} {'pool':>6} {'trueg':>6} {'vad':>6} {'S1':>6} {'S1+2':>6} {'fastvS':>7} {'fastvN':>7} "
          +" ".join(f'{x:>9}' for x in extra))
    for k in keeps:
        print(f"  {k:>6} "+" ".join(f"{m(acc[f'{x}_{k}']):>6.3f}" for x in ['pool','trueg','vad','s1','s12'])
              +f" {m(acc[f'fastvS_{k}']):>7.3f} {m(acc[f'fastvN_{k}']):>7.3f} "
              +" ".join(f"{m(acc[f'{x}_{k}']):>9.3f}" for x in extra))
    print("saved")

if __name__=='__main__': main()
