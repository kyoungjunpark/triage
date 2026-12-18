"""Stage decomposition at the DEPLOYED two-ratio operating points (L=2, PREC fusion).

For each benchmark at the operating points given by --ops, reports the deployed pipeline against its stages:
  full        : no compression (upper bound)
  random      : content-blind top-K (mean of 2 draws; floor)
  stage1      : Stage-1 prior top-K, no Stage-2  (K = r2*N)
  stage12     : DEPLOYED = shortlist (r1*N) -> L=2 PREC cut to K   (the pipeline)
  nocut       : Stage-1 shortlist (r1*N) at full depth (shortlist ceiling)
Faithful capture-replay for stage12; acc vs gold + fidelity vs full, n.

Run: see README.md.
"""
from __future__ import annotations
import os, sys, json, argparse
import gc as _gc
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# lib/ modules put their own dir first on sys.path, so pin the overlay's
# msweep_mcq into sys.modules before anything else can import the release copy.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('msweep_mcq', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'msweep_mcq.py'))
_mm = _ilu.module_from_spec(_spec); sys.modules['msweep_mcq'] = _mm; _spec.loader.exec_module(_mm)
assert hasattr(_mm, 'load_mmau05'), 'overlay msweep_mcq not loaded'
from model_loader import load_thinker
from probe_learnability import ridge_fit, ridge_pred
from ibm_baselines import uniform_pool
import early_cut_validate as ECV
from msweep_mcq import (load_race, load_mmsu, load_dream, build_seq,
                        observed_g, check_split, standard_split, run_meta)

RESULTS_DIR = os.environ.get("RESULTS_DIR", "./audio_attn/results")
from asr_full_matrix import _strat_valid, n_valid_tokens   # padding-aware bins


def _rb_tsm(wav, rate):
    """The waveform sped up by `rate`, pitch kept (WSOLA, audiotsm; 32-ms frames at 16 kHz)."""
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    out = ArrayWriter(channels=1)
    wsola(channels=1, speed=float(rate), frame_length=512, synthesis_hop=256).run(
        ArrayReader(np.ascontiguousarray(np.asarray(wav, dtype=np.float32)[None, :])), out)
    return out.data[0].astype(np.float32)


LOADERS = {'race': load_race, 'mmsu': load_mmsu, 'dream': load_dream}
from msweep_mcq import load_mmau05, load_mmar
LOADERS.update(mmau05=load_mmau05, mmar=load_mmar)

def pr(x):
    o = np.argsort(np.argsort(x)); return o / max(len(x) - 1, 1)


def avgpool1d(x, k=7):
    if k <= 1: return x
    pad = k // 2
    return np.convolve(np.pad(x, pad, mode='reflect'), np.ones(k)/k, mode='valid')


def ar_surprise(enc, k=4, lam=1.0):
    """Predictive-coding surprise: ridge-AR residual of e_i given the previous k tokens.

    Audio-native stand-in for LLMLingua's -log p(x_i | x_<i): an audio token is a continuous
    embedding, so there is no next-token distribution to read a self-information from. Selecting
    the top-K by this score IS the LLMLingua rule (keep the surprising tokens); we also score the
    inverse, because our rho measurements say the thinker attends to the PREDICTABLE tokens.

    Solved in the DUAL. The primal normal equations are (k*D)x(k*D) -- 8192x8192 for D=2048 --
    while there are only N-k rows, so the primal system is both huge and underdetermined; the
    dual is (N-k)x(N-k) and gives the identical ridge solution.
    """
    import numpy as _np
    X = _np.asarray(enc, dtype=_np.float64)
    if X.ndim != 2 or X.shape[0] <= k + 1:
        return _np.zeros(max(len(X), 0))
    N = X.shape[0]
    ctx = _np.concatenate([X[i:N - k + i] for i in range(k)], axis=1)   # [N-k, k*D]
    tgt = X[k:]                                                        # [N-k, D]
    G = ctx @ ctx.T                                                    # [N-k, N-k]
    try:
        alpha = _np.linalg.solve(G + lam * _np.eye(G.shape[0]), tgt)
    except _np.linalg.LinAlgError:
        return _np.zeros(N)
    res = _np.linalg.norm(tgt - G @ alpha, axis=1)
    if not _np.all(_np.isfinite(res)):
        return _np.zeros(N)
    return _np.concatenate([_np.full(k, float(res.mean())), res])      # pad the unpredictable head


def ar_surprise_itpc(enc, K, k=4, lam=1.0, n_chunks=8, keep_high=True):
    """LLMLingua's ITPC, ported to audio: iterative, budget-aware self-information selection.

    LLMLingua's least-obvious component is that token self-information must be re-estimated on the
    ALREADY-COMPRESSED prefix -- once you delete tokens, the conditional distribution of what
    follows changes, so scoring every token once against the original context is wrong. Scoring
    the whole clip in one pass (our `surprise` arm) is exactly that wrong version; this arm is the
    iterative one.

    We walk the clip in `n_chunks` segments. Within a segment each token is predicted from the last
    k tokens that SURVIVED, not from its original neighbours, and we keep that segment's share of
    the budget by residual. Prediction uses the dual form so we never materialise the [k*D, D]
    weight matrix: pred = (c @ ctx.T) @ alpha.

    Returns the kept indices (a selection, not a score, because the procedure is budget-aware).
    """
    import numpy as _np
    X = _np.asarray(enc, dtype=_np.float64)
    N = X.shape[0]
    K = int(max(1, min(K, N)))
    if N <= k + 2 or K >= N:
        return _np.arange(N)[:K]
    ctx = _np.concatenate([X[i:N - k + i] for i in range(k)], axis=1)     # [N-k, k*D]
    tgt = X[k:]
    G = ctx @ ctx.T
    try:
        alpha = _np.linalg.solve(G + lam * _np.eye(G.shape[0]), tgt)      # [N-k, D]
    except _np.linalg.LinAlgError:
        return _np.sort(_np.argsort(-_np.linalg.norm(X, axis=1))[:K])
    kept = list(range(min(k, N)))          # seed the context with the first k tokens
    bounds = _np.linspace(len(kept), N, n_chunks + 1).astype(int)
    budget_left = K - len(kept)
    for ci in range(n_chunks):
        lo, hi = bounds[ci], bounds[ci + 1]
        idx = list(range(lo, hi))
        if not idx:
            continue
        remaining_tokens = N - lo
        take = int(round(budget_left * len(idx) / max(remaining_tokens, 1))) if ci < n_chunks - 1 else budget_left
        take = int(max(0, min(take, len(idx))))
        # `kept` is only extended after this chunk finishes, so the context -- and therefore the
        # prediction -- is the same for every token in the chunk. Computing it once instead of
        # once per token is the whole difference between 108 s and under a second per clip.
        c = X[kept[-k:]].reshape(1, -1) if len(kept) >= k else X[:k].reshape(1, -1)
        pred = (c @ ctx.T) @ alpha                                        # [1, D], dual form
        res = _np.linalg.norm(X[lo:hi] - pred, axis=1)
        order = _np.argsort(-res) if keep_high else _np.argsort(res)
        chosen = sorted(idx[t] for t in order[:take])
        kept.extend(chosen)                # survivors become the context for the next chunk
        budget_left -= len(chosen)
        if budget_left <= 0:
            break
    return _np.array(sorted(set(kept))[:K])


def energy_score(wav, N):
    """Per-audio-token acoustic RMS energy (VAD proxy: 'loud frames carry content')."""
    wav = np.asarray(wav, dtype=np.float64); Lw = len(wav); rms = np.zeros(N, dtype=np.float32)
    for i in range(N):
        seg = wav[int(i * Lw / N):int((i + 1) * Lw / N)]
        if len(seg): rms[i] = float(np.sqrt((seg ** 2).mean() + 1e-12))
    return rms


import math as _math
_HR = {}   # HeadRouter state, populated in main() if hr_cfg/ exists (cap filled by q/k hooks)
def _softmax_rows(A):
    A = A - A.max(axis=1, keepdims=True); e = np.exp(A); return e / (e.sum(axis=1, keepdims=True) + 1e-12)
def _dart(ef, K, npiv=8, seed=0, pivot='knorm'):
    """DART (Wen et al.): drop duplicates, not 'unimportant' tokens.

    Faithful to the paper's defaults: 8 pivots chosen by maximum K-norm (the paper's default; it
    reports random pivots cost only ~1.2%, but also that 20 or more pivots degrade the method toward
    importance-based selection).
    Tokens are then kept in order of LOWEST cosine similarity to any pivot; pivots are always kept.
    """
    N = ef.shape[0]
    if K >= N: return np.arange(N)
    X = ef / (np.linalg.norm(ef, axis=1, keepdims=True) + 1e-9)
    npiv = min(npiv, max(1, N // 2))
    if pivot == 'random':
        piv = np.random.default_rng(seed).permutation(N)[:npiv]
    else:                                    # paper default: largest K-norm (L1 norm of the K rows)
        piv = np.argsort(np.abs(ef).sum(axis=1))[-npiv:]
    sim = (X @ X[piv].T).max(axis=1)
    sim[piv] = -np.inf                       # pivots are always retained
    return np.sort(np.argsort(sim)[:K])
def _headrouter_score(N, s):
    # faithful HeadRouter importance (DabDans/HeadRouter): no-RoPE QK @HL, softmax marginal p_h,
    # entropy selectivity, std spread, gaussian soft-mix of calibrated head profiles, weighted sum.
    cap = _HR['cap']; Q = cap['q'][0].float().cpu().numpy(); K = cap['k'][0].float().cpu().numpy()
    T = Q.shape[0]; e = s + N; Hq = _HR['Hq']; hd = _HR['hd']; grp = _HR['grp']
    Qh = Q.reshape(T, Hq, hd); Kh = K.reshape(T, _HR['Hkv'], hd); Qt = Qh[e:]
    ph = np.zeros((Hq, N))
    for h in range(Hq):
        A = (Qt[:, h, :] @ Kh[s:e, h // grp, :].T) / _math.sqrt(hd); ph[h] = _softmax_rows(A).mean(axis=0)
    sel = 1.0 - (-(ph * np.log(ph + 1e-12)).sum(1)) / _math.log(max(N, 2)); spread = float(sel.std())
    cen = _HR['centers']; sig = _HR['sigma']; pn = _HR['pnames']
    lo = np.array([-(spread - float(cen[n])) ** 2 / (2 * sig ** 2) for n in pn]); al = np.exp(lo - lo.max()); al /= al.sum()
    wv = sum(al[i] * _HR['prof'][pn[i]] for i in range(len(pn))); wv = wv / (wv.sum() + 1e-12)
    return (wv[:, None] * ph).sum(0)


@torch.no_grad()
def select_plus_pool(enc, sel_idx, K, n_pool):
    """Iso-cost hybrid: (K - n_pool) selected tokens at full resolution, plus n_pool tokens that
    mean-pool everything dropped, all returned in chronological order.

    sel_idx indexes into enc and is assumed to be the selector's top-K; we keep its best
    (K - n_pool) and give the freed slots to a uniform pooling of the complement.
    """
    import numpy as _n
    N = enc.shape[0]
    n_keep = max(1, int(K) - int(n_pool))
    keep = _n.sort(_n.asarray(sel_idx)[-n_keep:])          # sel_idx is ascending in score
    mask = _n.ones(N, bool); mask[keep] = False
    rest = _n.nonzero(mask)[0]
    if len(rest) == 0 or n_pool <= 0:
        return enc[_n.sort(keep)], _n.sort(keep).astype(float)
    groups = [g for g in _n.array_split(rest, min(int(n_pool), len(rest))) if len(g)]
    pooled = torch.stack([enc[g].mean(0) for g in groups]).to(enc.dtype)
    pos = _n.array([float(g.mean()) for g in groups])
    toks = torch.cat([enc[_n.sort(keep)], pooled], 0)
    allpos = _n.concatenate([_n.sort(keep).astype(float), pos])
    order = _n.argsort(allpos)
    return toks[order], allpos[order]


def adaptive_keep_pool(enc, score_full, sel_idx, K, pool_budget=None, cap=0.4):
    """Keep the top tokens, then spend a pooled budget only where pooling is worth it.

    score_full is a per-token importance over all N tokens (already percentile-ranked upstream);
    sel_idx is the selector's top-K, ascending in score. Regions are maximal runs of consecutive
    dropped indices. Each region gets slots in proportion to (its share of the dropped importance
    mass) x (its homogeneity), where homogeneity is 1/(1+normalised within-region variance of the
    encoder states). Regions that round to zero slots are dropped outright.

    Returns the token sequence in chronological order.
    """
    import numpy as _n
    N = enc.shape[0]
    K = int(K)
    sel = _n.asarray(sel_idx)
    if pool_budget is None:
        pool_budget = max(1, K // 4)
    pool_budget = int(min(pool_budget, max(0, K - 1)))
    if pool_budget <= 0:
        keep = _n.sort(sel[-K:])
        return enc[keep]

    keep = _n.sort(sel[-(K - pool_budget):])
    mask = _n.ones(N, bool); mask[keep] = False
    rest = _n.nonzero(mask)[0]
    if len(rest) == 0:
        return enc[_n.sort(sel[-K:])]

    # maximal runs of consecutive dropped indices
    cuts = _n.nonzero(_n.diff(rest) > 1)[0] + 1
    regions = [r for r in _n.split(rest, cuts) if len(r)]

    encf = enc.float()
    weights = []
    for r in regions:
        mass = float(_n.asarray(score_full)[r].sum())
        if len(r) > 1:
            seg = encf[r]
            var = float((seg - seg.mean(0, keepdim=True)).pow(2).sum(-1).mean())
            scale = float(seg.pow(2).sum(-1).mean()) + 1e-6
            homog = 1.0 / (1.0 + var / scale)
        else:
            homog = 1.0
        weights.append(mass * homog)
    weights = _n.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        return enc[_n.sort(sel[-K:])]

    # largest-remainder allocation, never more slots than a region has tokens
    share = weights / weights.sum() * pool_budget
    slots = _n.floor(share).astype(int)
    for i in _n.argsort(-(share - slots)):
        if slots.sum() >= pool_budget:
            break
        slots[i] += 1
    slots = _n.minimum(slots, _n.array([len(r) for r in regions]))

    toks, pos = [enc[keep]], [keep.astype(float)]
    for r, m in zip(regions, slots):
        if m <= 0:
            continue                                   # this region is dropped, not summarised
        for g in _n.array_split(r, int(m)):
            if len(g) == 0:
                continue
            toks.append(enc[g].mean(0, keepdim=True).to(enc.dtype))
            pos.append(_n.array([float(g.mean())]))
    allpos = _n.concatenate(pos)
    out = torch.cat(toks, 0)
    return out[_n.argsort(allpos)]


def adaptive_pool_budget(enc, score_full, sel_idx, K, cap=0.4):
    """How much of the K budget is worth spending on summaries, for this clip.

    The fraction of dropped importance mass that sits in homogeneous regions: if what we are
    dropping is unsummarisable noise, this is near zero and the clip keeps its full budget for
    selection.
    """
    import numpy as _n
    N = enc.shape[0]
    sel = _n.asarray(sel_idx)
    keep = _n.sort(sel[-int(K):])
    mask = _n.ones(N, bool); mask[keep] = False
    rest = _n.nonzero(mask)[0]
    sf = _n.asarray(score_full)
    if len(rest) == 0 or sf.sum() <= 0:
        return 0
    cuts = _n.nonzero(_n.diff(rest) > 1)[0] + 1
    encf = enc.float()
    good = 0.0
    for r in _n.split(rest, cuts):
        if len(r) == 0:
            continue
        if len(r) > 1:
            seg = encf[r]
            var = float((seg - seg.mean(0, keepdim=True)).pow(2).sum(-1).mean())
            scale = float(seg.pow(2).sum(-1).mean()) + 1e-6
            homog = 1.0 / (1.0 + var / scale)
        else:
            homog = 1.0
        good += float(sf[r].sum()) * homog
    frac = good / float(sf.sum())
    return int(round(min(cap, frac) * int(K)))


def evict_scores(thinker, pf, enc, tr, s, g_last, W, device, Lcut=2):
    """One eager forward over [pf, enc, tr]; return per-audio-token importance scores for
    oracle (g over last g_last), h2o (total accumulated attention), and snap (SnapKV: last-W
    window mean, summed over heads, then avg-pooled). All computed from the SAME forward."""
    N = enc.shape[0]
    seq = torch.cat([pf, enc, tr], 0).unsqueeze(0)
    am = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
    out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=True, return_dict=True)
    H = out.attentions[0].shape[1]
    g_win = np.zeros(N); h2o = np.zeros(N); snap_h = np.zeros((H, N))
    fastv = np.zeros(N); fastv_all = np.zeros(N)
    for li, att in enumerate(out.attentions):
        a = att[0, :, :, s:s+N].float()
        g_win += a[:, -g_last:, :].sum(dim=(0, 1)).cpu().numpy()
        h2o   += a.sum(dim=(0, 1)).cpu().numpy()
        snap_h += a[:, -W:, :].mean(dim=1).cpu().numpy()
        if li < Lcut:                                  # FastV: observed attn over first Lcut layers (full N)
            fastv += a[:, -g_last:, :].sum(dim=(0, 1)).cpu().numpy()
            fastv_all += a.sum(dim=(0, 1)).cpu().numpy()   # FastV as its own prose defines it:
            #   "average attention-score one token received from ALL other tokens" (Chen et al. 2024).
            #   The last-row reading is how HeadRouter characterises FastV; we report both.
    snap = avgpool1d(snap_h.sum(0), k=7)
    d = {'oracle': g_win, 'h2o': h2o, 'snap': snap, 'fastv': fastv, 'fastv_all': fastv_all}
    if _HR: d['headrouter'] = _headrouter_score(N, s)   # cap filled by hooks during THIS forward
    del out
    return d



@torch.no_grad()
def _row_targets(thinker, pf, enc, tr, s, device):
    """Attention onto the audio span read from different query-row sets.

    The last 8 rows of a chat template are boilerplate ("<|im_end|>", "<|im_start|>",
    "assistant", newlines), with no question content at all. 'audio'
    reads audio->audio attention, which is query-agnostic and therefore matches what a
    query-agnostic Stage-1 predictor can actually represent.
    """
    N = enc.shape[0]
    seq = torch.cat([pf, enc, tr], 0).unsqueeze(0)
    am = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
    out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=True,
                  return_dict=True)
    e = s + N
    audio = np.zeros(N); allr = np.zeros(N)
    for att in out.attentions:
        audio += att[0, :, s:e, s:e].sum(dim=(0, 1)).float().cpu().numpy()
        allr += att[0, :, :, s:e].sum(dim=(0, 1)).float().cpu().numpy()
    del out; torch.cuda.empty_cache()
    return {'audio': audio, 'allrows': allr}

def choice_p(lg_last, cids):
    letters = list(cids.keys())
    sc = np.array([max((lg_last[t].item() for t in cids[L]), default=-1e9) for L in letters])
    p = np.exp(sc - sc.max()); return p / p.sum()



@torch.no_grad()
def _hr_all_torch(caps, n, start, hq, hkv, hd, layer_ids):
    """No-RoPE debiased text->audio attention summed over ALL layers (uniform head weighting).

    `_headrouter_score` follows HeadRouter and reads layer 1 only; this variant matches how the
    target g is defined (all-layer attention mass), so the two form a target ablation.
    """
    import math as _m
    end = start + n; tot = None
    for li in layer_ids:
        c = caps.get(li)
        if not c or 'q' not in c or 'k' not in c: continue
        q = c['q'][0].float(); k = c['k'][0].float(); T = q.shape[0]
        if T <= end: continue
        qh = q.view(T, hq, hd)[end:]
        kh = k.view(T, hkv, hd)[start:end].repeat_interleave(max(1, hq // hkv), dim=1)
        logits = torch.einsum('qhd,nhd->hqn', qh, kh) / _m.sqrt(hd)
        v = logits.softmax(-1).mean(1).mean(0)
        # layers can sit on different GPUs under AA_SHARD; accumulate on the first one's
        tot = v if tot is None else tot + v.to(tot.device)
    return tot.float().cpu().numpy() if tot is not None else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', required=True, choices=list(LOADERS))
    p.add_argument('--model_id', required=True)
    p.add_argument('--arch', default='qwen2_5')
    p.add_argument('--device', default='cuda')
    p.add_argument('--data_root', default=os.environ.get('AA_DATA_ROOT', './audio_attn/data'))
    p.add_argument('--n_train', type=int, default=400)
    p.add_argument('--n_test', type=int, default=400)
    p.add_argument('--g_last', type=int, default=8)
    p.add_argument('--obs_rows', default='text', choices=['last8', 'text', 'all'],
                   help="query rows Stage-2's observed signal is read from")
    p.add_argument('--L', type=int, default=2)
    p.add_argument('--split_half', type=int, default=0, choices=(0, 1),
                   help='0 = the standard first EVAL_N of the seed-0 reserve; '
                        '1 = the disjoint second EVAL_N, for replicating a claim')
    p.add_argument('--max_tok', type=int, default=0,
                   help='skip clips whose encoder emits more than this many tokens (0=off); the reserve backfills so the cell still reaches --n_test, and the count is recorded as n_skipped_too_long')
    p.add_argument('--max_sec', type=float, default=0.0, help='truncate each clip wav to this many seconds (0=off); needed for 30B long-audio (RACE) to avoid O(N^2) eager-attn CUDA OOM')
    p.add_argument('--ops', required=True, help='operating points, "tier:r1,r2;tier:r1,r2", e.g. '
                   '"conservative:0.85,0.65;aggressive:0.35,0.25" (App. H prints each model\'s)')
    p.add_argument('--cons_only', default='', help='comma list of arms; at the operating point named '
                   '"conservative" in --ops only, compute just these arms (must include full); '
                   'other operating points run every requested arm')
    p.add_argument('--only', default='', help='comma list of methods to compute (skip forwards for the rest, keep existing). e.g. headrouter,dart,stage12hr,fastv_mk')
    p.add_argument('--prior_npy', default='',
                   help='load a frozen Stage-1 prior instead of refitting one here. Deployed '
                        'MCQ setting: one universal prior per model, so every table shares the '
                        'same Stage-1 and (via FIT_N) the same eval clips.')
    p.add_argument('--prior_target', default='g', choices=('g', 'norope', 'audio', 'allrows'),
                   help="what Stage-1 regresses onto. 'g' = raw all-layer attention; "
                        "'norope' = the layer-1 RoPE-debiased score. The positional part of raw "
                        "attention is a function of token index, so a per-token content embedding "
                        "cannot predict it; removing it makes the target learnable (same ceiling, "
                        "much higher rho). 'audio' = attention among AUDIO rows only, which is "
                        "query-agnostic like the predictor itself; 'allrows' = every query row.")
    p.add_argument('--out_tag', default='', help='suffix for the results filename (an existing file is not overwritten)')
    p.add_argument('--tsmooth_w', type=int, default=3, help='temporal window (token positions) for s12_tsmooth obs smoothing')
    a = p.parse_args()
    # One output file and one checkpoint per shard: under AA_FULLSET=1 the complete-set loader keeps
    # items[i::k] for AA_RB_SHARD=i/k, so the shard must be part of --out_tag.
    _sh = os.environ.get('AA_RB_SHARD') or (os.environ.get('AA_SHARD', '') if '/' in os.environ.get('AA_SHARD', '') else '')
    if os.environ.get('AA_FULLSET') == '1' and _sh:
        _si, _sk = _sh.split('/')
        if f'_s{_si}of{_sk}' not in a.out_tag:
            raise SystemExit(f'AA_RB_SHARD={_sh}: add _s{_si}of{_sk} to --out_tag (one output file and checkpoint per shard)')
    check_split(a.bench, a.n_train, a.n_test)
    # One rng shared by the random arms: draws depend on loop order (ops, items, arms), so
    # --only or a resumed run changes the later draws.
    rng = np.random.default_rng(0); dev = a.device
    only_set = set(x.strip() for x in a.only.split(',') if x.strip()) or None
    want = lambda c: (only_set is None) or (c in only_set)
    # FastV / HeadRouter scores need layers 0..L-1 only; the all-layer forward stays for
    # the arms that read every layer
    _rb_light = only_set is not None and not (only_set & {'oracle', 'h2o', 'snap', 'headrouter_all'})
    _rb_speed = {}
    _rb_spdtri = {}   # speed_tri per item: N, K, N3, mK3, K3, f

    _rb_spd_empty = {}   # speed arm: per item, the speed-ups whose encode left no audio token
    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    core, layers, norm, lm_head = ECV.get_core(thinker); nlayers = len(layers)
    _CAPS = {}                                  # per-layer Q/K for the all-layer no-RoPE target
    def _mkcap(li, which):
        def h(_m, _i, o): _CAPS.setdefault(li, {})[which] = o.detach()
        return h
    # Phi-4 fuses Q/K/V into one `qkv_proj`, so there is nothing to hook per-projection: these
    # all-layer captures (the no-RoPE target) are skipped, and the fused-qkv block below sets
    # HeadRouter up from that projection.
    _NOQK = not (hasattr(layers[0].self_attn, 'q_proj') and hasattr(layers[0].self_attn, 'k_proj'))
    if _NOQK:
        print(f'NOTE: {a.arch} attention has no separate q_proj/k_proj '
              f'({type(layers[0].self_attn).__name__}); the all-layer no-RoPE captures are off '
              f'for this run.', flush=True)
    else:
        for _li, _lay in enumerate(layers):
            _lay.self_attn.q_proj.register_forward_hook(_mkcap(_li, 'q'))
            _lay.self_attn.k_proj.register_forward_hook(_mkcap(_li, 'k'))
    _ALLL = list(range(nlayers)); _HRQ = None
    # HeadRouter setup (optional): needs hr_cfg/ with routing.json + {semantic,uniform,acoustic}.json
    _hrdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hr_cfg')
    if a.only and 'headrouter' in a.only.split(',') and not os.path.isdir(_hrdir):
        raise SystemExit('headrouter requested but hr_cfg/ is missing at ' + _hrdir)
    if os.path.isdir(_hrdir) and not _NOQK:
        import json as _json
        _R = _json.load(open(os.path.join(_hrdir, 'routing.json')))
        HLi = min(1, len(layers) - 1); qpj = layers[HLi].self_attn.q_proj; kpj = layers[HLi].self_attn.k_proj   # HeadRouter probe on LM layer 1 (below the layer-2 cut)
        Dq = qpj.out_features; Dk = kpj.out_features; hd = getattr(thinker.config, 'head_dim', None)
        if not hd:
            for c in [thinker.config] + [getattr(thinker.config, x) for x in dir(thinker.config) if x.endswith('config')]:
                nh = getattr(c, 'num_attention_heads', None)
                if nh and Dq % nh == 0: hd = Dq // nh; break
        hd = hd or 128   # 128 if the config gives no head size
        _HR.update(cap={}, Hq=Dq // hd, Hkv=Dk // hd, hd=hd, grp=max(1, (Dq // hd) // max(1, Dk // hd)),
                   centers=_R['centers'], sigma=float(_R['sigma']), pnames=['semantic', 'uniform', 'acoustic'],
                   prof={n: np.array(_json.load(open(os.path.join(_hrdir, f'{n}.json')))['weights'], float) for n in ['semantic', 'uniform', 'acoustic']})
        if any(len(v) != _HR['Hq'] for v in _HR['prof'].values()):   # profiles are 3B-specific (16 heads)
            print(f"WARN: HR profile dim != Hq={_HR['Hq']}; falling back to UNIFORM head weights (no-RoPE probe only)", flush=True)
            _HR['prof'] = {n: np.ones(_HR['Hq']) / _HR['Hq'] for n in _HR['pnames']}
        qpj.register_forward_hook(lambda m, i, o: _HR['cap'].__setitem__('q', o.detach()))
        kpj.register_forward_hook(lambda m, i, o: _HR['cap'].__setitem__('k', o.detach()))
        _HRQ = (_HR['Hq'], _HR['Hkv'], _HR['hd'])
        print(f'HeadRouter enabled: HL={HLi} Hq={_HR["Hq"]} Hkv={_HR["Hkv"]} hd={hd} (all {nlayers} layers hooked)', flush=True)
    # Phi-4 fuses Q/K/V into one `qkv_proj`. Slice its output ([Q | K | V]) instead of hooking
    # separate projections. The Qwen-3B head profiles do not fit its 24 heads, so the head weights are
    # uniform -- the same fallback the 30B and Voxtral take above. The per-layer _CAPS / _HRQ arms stay off.
    _fused_qkv = _NOQK and hasattr(layers[0].self_attn, 'qkv_proj')
    if os.path.isdir(_hrdir) and _fused_qkv:
        _Rf = json.load(open(os.path.join(_hrdir, 'routing.json')))
        HLi = min(1, len(layers) - 1); _cf = thinker.config
        _nh = _cf.num_attention_heads; _nkv = getattr(_cf, 'num_key_value_heads', None) or _nh
        _hdf = getattr(_cf, 'head_dim', None) or _cf.hidden_size // _nh
        _Dqf, _Dkf = _nh * _hdf, _nkv * _hdf
        _qkv = layers[HLi].self_attn.qkv_proj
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
    # msweep_mcq.standard_split is THE split for every MCQ number: FIT_N[bench] clips fit Stage-1,
    # EVAL_N are scored, and any clip whose AUDIO was used for the fit is dropped from eval -- DREAM
    # and RACE reuse one recording across several questions, so an index-based split alone does not
    # guarantee audio-level disjointness.
    train, test = standard_split(a.bench, a.data_root, LOADERS)
    if os.environ.get('AA_FULLSET') == '1':
        a.n_test = len(test)
        print(f'AA_FULLSET: scoring all {a.n_test} items of this shard', flush=True)
    if a.split_half:                      # disjoint second draw from the same reserve
        # The rotation only yields a DISJOINT draw when the reserve holds two full draws; refuse
        # otherwise.
        if len(test) < 2 * a.n_test:
            raise SystemExit(
                f"[split_half] {a.bench}: reserve is {len(test)} but a disjoint second draw of "
                f"n_test={a.n_test} needs {2 * a.n_test}. The rotation would re-score "
                f"{2 * a.n_test - len(test)} items the first draw already scored. Lower --n_test "
                f"to {len(test) // 2} (and re-run the first draw at the same n so the two halves "
                f"are comparable), or replicate this benchmark another way.")
        test = test[len(test) // 2:] + test[:len(test) // 2]
    # standard_split returns a reserve (2x EVAL_N). Keep the target separate from the
    # list we may walk, and stop the loop once a.n_test items have actually been scored.
    _eval_target = a.n_test
    # --max_sec caps outlier clips whose eager attention does not fit in memory (e.g. two DREAM
    # clips of >4 min, N=6546, against a median of ~45 s); the cap binds only on such items.
    if a.max_sec and a.max_sec > 0:
        lim = int(a.max_sec * 16000)
        for it in train + test:
            if len(it["wav"]) > lim:
                it["wav"] = it["wav"][:lim]
    if a.ops.strip():
        ops = {}
        for part in a.ops.split(';'):
            part = part.strip()
            if not part:
                continue
            tier, rr = part.split(':')
            r1, r2 = (float(x) for x in rr.split(','))
            ops[tier.strip()] = (r1, r2)
    if not ops:
        raise SystemExit('--ops needs at least one "tier:r1,r2"')
    print(f"bench={a.bench} ops={ops} L={a.L} train={len(train)} test={len(test)}", flush=True)

    # Two priors from the same forwards. `w` predicts raw all-layer attention g; `whr` predicts
    # the layer-1 no-RoPE debiased score, i.e. it distils the observed selector into a pre-thinker
    # predictor. Both targets are label-free.
    Xtr, ytr, yhr, yha = [], [], [], []
    yrow = {'audio': [], 'allrows': []}
    _skip_fit = bool(a.prior_npy) and os.environ.get('AA_SKIP_LOCAL_FIT') == '1'
    if _skip_fit:
        print('AA_SKIP_LOCAL_FIT=1: skipping the local fit; the frozen --prior_npy '
              'overwrites it. No whr / row-target prior will exist, so only arms '
              'that use the frozen prior are valid in this run.', flush=True)
    for it in (() if _skip_fit else train):
        try:
            pf, enc, tr, s, _ = build_seq(proc, thinker, audio_tok, it, dev, a.arch)
            g = observed_g(thinker, pf, enc, tr, s, a.g_last, dev)
            hr = _headrouter_score(enc.shape[0], s) if _HR else None   # hooks filled by that forward
            hra = _hr_all_torch(_CAPS, enc.shape[0], s, _HRQ[0], _HRQ[1], _HRQ[2], _ALLL) if _HRQ else None
            grows = (_row_targets(thinker, pf, enc, tr, s, dev)
                     if a.prior_target in ('audio', 'allrows') else {})   # extra forward: only if used
        except Exception as ex:
            torch.cuda.empty_cache()
            print(f"  train err: {str(ex)[:150]}", flush=True)
            continue
        Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
        if hr is not None:
            h = np.asarray(hr, float); yhr.append((h - h.mean()) / (h.std() + 1e-9))
        if hra is not None:
            ha = np.asarray(hra, float); yha.append((ha - ha.mean()) / (ha.std() + 1e-9))
        for _k, _v in grows.items():
            _z = np.asarray(_v, float); yrow[_k].append((_z - _z.mean()) / (_z.std() + 1e-9))
    w_g = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr)) if Xtr else None
    whr = (ridge_fit(np.concatenate(Xtr), np.concatenate(yhr))
           if Xtr and len(yhr) == len(Xtr) and yhr else None)
    W_row = {k: (ridge_fit(np.concatenate(Xtr), np.concatenate(v))
                 if Xtr and len(v) == len(Xtr) and v else None)
             for k, v in yrow.items()}
    w = whr if (a.prior_target == 'norope' and whr is not None) else w_g
    if a.prior_target in W_row and W_row[a.prior_target] is not None:
        w = W_row[a.prior_target]
    if a.prior_target == 'norope' and whr is None:
        print('WARNING: no-RoPE target requested but unavailable; falling back to g', flush=True)
    if a.prior_npy:
        if not os.path.basename(a.prior_npy).startswith(f'universal_prior_{a.arch}'):
            raise SystemExit(f'[prior] {a.prior_npy} is not a {a.arch} prior')
        w = torch.as_tensor(np.load(a.prior_npy), dtype=torch.float32)   # loaded as in experiments/overlay
        print(f'Stage-1 prior = FROZEN {a.prior_npy} (local fit ignored)', flush=True)
    else:
        print('Stage-1 prior target = %s (fit locally)' % a.prior_target, flush=True)
    wha = ridge_fit(np.concatenate(Xtr), np.concatenate(yha)) if len(yha) == len(Xtr) and yha else None
    print(f"prior trained on {len(Xtr)} clips (no-RoPE-target prior: {'yes' if whr is not None else 'no'})", flush=True)

    @torch.no_grad()
    def fresh(pf, sel_enc, tr):
        seq = torch.cat([pf, sel_enc, tr], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        return thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True).logits[0, -1]

    class _RbStop(Exception):
        pass

    @torch.no_grad()
    def _rb_early(seq, Lc):
        """Run layers 0..Lc-1 only; return their attention maps and layer Lc's captured
        input (args, kwargs), from which ECV.replay_from_L continues. Weights come from hooks, not
        output_attentions: a forward stopped by an exception would leave transformers' attention
        recorders patched in. output_attentions=True is tried only if a model returns no weights
        without it (Phi-4's remote code, which has no such recorders)."""
        att, cap = {}, {}
        def _ah(i):
            def h(_m, _inp, out):
                att[i] = out[1]
            return h
        def _stop(_m, args, kwargs):
            cap[Lc] = (args, kwargs)
            raise _RbStop
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        for oa in (False, True):
            hs = [layers[i].self_attn.register_forward_hook(_ah(i)) for i in range(Lc)]
            hs.append(layers[Lc].register_forward_pre_hook(_stop, with_kwargs=True))
            try:
                thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, output_attentions=oa,
                        return_dict=True)
            except _RbStop:
                pass
            finally:
                for h in hs:
                    h.remove()
            if Lc in cap and all(att.get(i) is not None for i in range(Lc)):
                return att, cap
            att.clear(); cap.clear()
        raise RuntimeError('no attention weights from layers 0..L-1')

    @torch.no_grad()
    def _rb_scores(pf, enc, tr, s, N):
        """evict_scores' FastV, FastV-all and HeadRouter scores, same arithmetic, from
        layers 0..L-1 alone, plus layer L's captured input for the continued arms."""
        seq = torch.cat([pf, enc, tr], 0).unsqueeze(0)
        att, cap = _rb_early(seq, a.L)
        fastv = np.zeros(N); fastv_all = np.zeros(N)
        for li in range(a.L):
            x = att[li][0, :, :, s:s + N].float()
            fastv += x[:, -a.g_last:, :].sum(dim=(0, 1)).cpu().numpy()
            fastv_all += x.sum(dim=(0, 1)).cpu().numpy()
        d = {'fastv': fastv, 'fastv_all': fastv_all, 'cap': cap, 'S': int(seq.shape[1])}
        if _HR:
            d['headrouter'] = _headrouter_score(N, s)   # the layer-1 q/k hooks fired in this forward
            if want('headrouter_uni_cont'):
                _p = _HR['prof']
                _HR['prof'] = {n: np.ones(_HR['Hq']) / _HR['Hq'] for n in _HR['pnames']}
                try:
                    d['headrouter_uni'] = _headrouter_score(N, s)
                finally:
                    _HR['prof'] = _p
        return d

    @torch.no_grad()
    def capture(pf, enc, idx1, tr, s):
        mK = len(idx1)
        seq = torch.cat([pf, enc[idx1], tr], 0).unsqueeze(0)
        att, cap = _rb_early(seq, a.L)
        H = att[0].shape[1]
        cum = np.zeros((H, mK))
        # Which query rows Stage-2 observes. 'last8' reads the trailing g_last positions, which
        # on a chat template are boilerplate ('<|im_end|>', 'assistant', ...); 'text' reads every
        # prompt row after the audio span; 'all' reads every row.
        qrow = slice(None, None) if a.obs_rows == 'all' else (
            slice(s + mK, None) if a.obs_rows == 'text' else slice(-a.g_last, None))
        for l in range(a.L):
            cum += att[l][0, :, qrow, s:s + mK].sum(dim=1).float().cpu().numpy()
        obs = pr(cum.sum(0)); conf = pr(cum.mean(0) / (cum.std(0) + 1e-8))
        return cap, obs, conf

    _sur_cache = {}   # one ridge-AR solve per clip, reused across keep budgets
    CFG = ['s1_cov', 'fastv_cont', 'fastv_all_cont', 'headrouter_cont', 'headrouter_uni_cont', 'speed', 'full', 'random', 'random_mk', 'pool', 'pool_mk', 'vad', 'vad_mk', 'fastv', 'fastv_mk', 'oracle', 'stage1', 'stage12', 'stage12hr', 's12_hrprec', 's12_efix', 's12_evac', 's12_tsmooth', 'nocut', 'h2o', 'snap', 'headrouter', 'dart', 'fastv_all', 'dart_rand', 'stage1hr', 's12hr_prior', 'stage1hrall', 's12hrall_prior', 'randmk_obs', 'randmk_prec', 'surprise', 'surprise_inv', 'surprise_itpc', 'surprise_itpc_inv', 'prec_orth', 'prec_orth1', 'headrouter_all', 's12hr_energy', 's12hr_novelty', 's12hr_surprise', 's12_pool25', 's12_pool12', 's1_pool25', 's12_adapt', 's12_adaptv', 's12_cov', 's12_hrprec_cov']
    if only_set and 'speed_tri' in only_set:
        CFG.append('speed_tri')   # listed only when requested
    W = 32  # SnapKV / H2O recency window (constant)
    out = {'bench': a.bench, 'ops': ops, 'L': a.L, 'grid': {}}
    out['meta'] = run_meta(a, train, test)
    if os.environ.get('AA_FULLSET') == '1':
        out['meta']['rb_items'] = [{k: it.get(k) for k in ('rb_key', 'rb_in_fit', 'rb_fit_audio', 'rb_fit_article', 'task', 'subcat', 'rb_gold_rule', 'rb_n_dedup')}
                                   for it in test]
        out['meta']['rb_shard'] = os.environ.get('AA_RB_SHARD') or os.environ.get('AA_SHARD', '')
    escache = {}  # per-item {oracle,h2o,snap} scores from ONE forward (shared across ops)
    _rb_fullc = {}  # AA_RB_FULLCACHE: each item's full-audio logits, shared across ops
    # Faithful capture-replay is the deployed pipeline (shortlist mK through layers 1..L still
    # shapes the survivors via attention, then cut to K at L). Replay matches a full forward
    # bit-exactly on qwen2_5 and qwen3 MoE (early_cut_validate --selfcheck, transformers 4.57).
    # reforward stays ONLY as a genuine try/except fallback if a replay ever raises; it is NOT
    # the pipeline (it reruns just the final K from scratch, dropping the mK-through-early-layers
    # context) and understates stage12. stage1/oracle/pool/random/h2o/snap use fresh().
    stage12_mode = ['faithful']
    # A replay that raises falls back to a fresh forward. Count it per arm (warn once per arm),
    # and count the items run in each stage12_mode (mode at the end of the item); both go to out['meta'].
    _rb_fallback = {}
    _rb_mode_n = {'faithful': 0, 'reforward': 0}
    def _note_fallback(nm, ex, warn=True):
        if warn and nm not in _rb_fallback:
            print(f"  WARNING [{nm}] replay failed ({str(ex)[:60]}); fresh forward instead "
                  f"(counted in meta.replay_fallbacks)", flush=True)
        _rb_fallback[nm] = _rb_fallback.get(nm, 0) + 1
    # ---- checkpoint / resume -------------------------------------------------------------
    # Per-item scores are flushed every CKPT_EVERY items; on restart the finished items are
    # reloaded and skipped, so a run can be resumed as many times as it takes.
    OOM_RUN_ABORT = 20   # consecutive OOMs that mean the run is poisoned, not unlucky
    CKPT_EVERY = 20
    _out_fn = f"{RESULTS_DIR}/ablnamed_{a.arch}_{a.bench}{a.out_tag}.json"
    ckpt_fn = _out_fn.replace('.json', '_ckpt.json')   # fn itself is only bound later
    ckpt = {}
    if os.path.exists(ckpt_fn):
        try:
            ckpt = json.load(open(ckpt_fn))
            done_n = {k: len(v.get('full', {})) for k, v in ckpt.items()}
            print(f'resuming from {ckpt_fn}: {done_n}', flush=True)
        except Exception as ex:
            print(f'checkpoint unreadable ({str(ex)[:60]}), starting fresh', flush=True)

    def _flush_ckpt(op, peritem):
        ckpt[op] = {c: {str(k): v for k, v in d.items()} for c, d in peritem.items() if d}
        tmp = ckpt_fn + '.tmp'
        json.dump(ckpt, open(tmp, 'w'))
        os.replace(tmp, ckpt_fn)        # atomic: a kill mid-write must not corrupt the file

    _rb_want0 = want
    _rb_cons = set(x for x in a.cons_only.split(',') if x)
    if _rb_cons and 'full' not in _rb_cons:
        raise SystemExit('--cons_only must include full (resume keys on it)')
    for op, (r1, r2) in ops.items():
        # --cons_only narrows want() for this budget; the closures below read it per call
        want = _rb_want0 if (op != 'conservative' or not _rb_cons) else (lambda c: _rb_want0(c) and c in _rb_cons)
        res = {c: {'acc': [], 'fid': []} for c in CFG}
        peritem = {c: {} for c in CFG}   # ti -> acc, for paired tests across methods
        done_ti = set()
        if op in ckpt:
            for c, d in ckpt[op].items():
                if c not in peritem:
                    continue
                for k, v in d.items():
                    peritem[c][int(k)] = v
                    res[c]['acc'].append(v)
            done_ti = set(peritem.get('full', {}))
            print(f'  {op}: {len(done_ti)} items restored, {len(test)-len(done_ti)} to go',
                  flush=True)
        nseen = len(done_ti)
        n_oom = [0]; n_oom_run = [0]; n_toolong = [0]
        for ti, it in enumerate(test):
            if nseen >= _eval_target:
                break          # exactly the target, drawing from the reserve if clips failed
            if ti in done_ti:
                continue
            try:
                pf, enc, tr, s, cids = build_seq(proc, thinker, audio_tok, it, dev, a.arch)
                N = enc.shape[0]; tlen = tr.shape[0]; letters = list(cids.keys())
                if a.max_tok and N > a.max_tok:
                    # One oversized clip is enough to poison the allocator for every clip after
                    # it, so refuse it before the first forward rather than after.
                    n_toolong[0] += 1
                    del pf, enc, tr
                    torch.cuda.empty_cache()
                    continue
                sc = ridge_pred(w, enc.float().cpu().numpy())
                K = max(1, int(N * r2)); mK = min(N, max(K, int(N * r1)))
                NV = n_valid_tokens(N, it['wav'], a.arch) if os.environ.get('AA_RB_REALTOK') else N   # real-audio tokens
                K = max(1, int(NV * r2)); mK = min(NV, max(K, int(NV * r1)))
                _lgf = _rb_fullc.get(ti) if os.environ.get('AA_RB_FULLCACHE') else None
                if _lgf is None:
                    _lgf = fresh(pf, enc, tr).detach().clone()   # a [V] copy: the view would pin the full [S, V] logits
                    if os.environ.get('AA_RB_FULLCACHE'): _rb_fullc[ti] = _lgf
                full_p = choice_p(_lgf, cids); fa = int(full_p.argmax())
                def rec(c, lg):
                    pp = choice_p(lg, cids); pa = int(pp.argmax())
                    ok = 1.0 if letters[pa] == it['gold'] else 0.0
                    res[c]['acc'].append(ok); res[c]['fid'].append(float(pp[fa]))
                    peritem[c][ti] = ok      # paired comparisons need per-item outcomes
                want('full') and rec('full', _lgf)
                if want('random'):
                    _rr = []
                    for _ in range(2):
                        sel = np.sort(rng.permutation(NV)[:K]); rec('random', fresh(pf, enc[sel], tr)); _rr.append(peritem['random'][ti])
                    peritem['random'][ti] = float(np.mean(_rr))   # per item, both draws (the grid's mean)
                # audio-only baselines ALSO at the shortlist budget mK (N->mK, fair vs Stage-1 shortlist)
                # one forward -> oracle/h2o/snap/fastv/headrouter scores; needed if any score-based method wanted
                want('random_mk') and rec('random_mk', fresh(pf, enc[np.sort(rng.permutation(NV)[:mK])], tr))
                want('pool') and rec('pool', fresh(pf, uniform_pool(enc[:NV], K).to(enc.dtype), tr))
                want('pool_mk') and rec('pool_mk', fresh(pf, uniform_pool(enc[:NV], mK).to(enc.dtype), tr))
                need_es = any(want(c) for c in ('fastv', 'fastv_all', 'oracle', 'h2o', 'snap',
                                                'headrouter', 'headrouter_all', 'fastv_cont', 'fastv_all_cont',
                                                'headrouter_cont', 'headrouter_uni_cont'))
                es = None
                if need_es and _rb_light:
                    es = _rb_scores(pf, enc, tr, s, N)   # per (item, op): holds layer L's input, so not cached
                elif need_es:
                    if ti not in escache:
                        escache[ti] = evict_scores(thinker, pf, enc, tr, s, a.g_last, W, dev, Lcut=a.L)
                        # read the all-layer no-RoPE score from THAT full-N forward: every later
                        # fresh() call overwrites the per-layer Q/K hooks with a shorter sequence.
                        if _HRQ is not None:
                            escache[ti]['hr_all'] = _hr_all_torch(_CAPS, N, s, _HRQ[0], _HRQ[1], _HRQ[2], _ALLL)
                    es = escache[ti]
                # vad: energy top-K (loudness heuristic)
                want('vad') and rec('vad', fresh(pf, enc[np.sort(np.argsort(energy_score(it['wav'], NV))[-K:])], tr))
                if want('surprise') or want('surprise_inv'):
                    _sur = _sur_cache.get(id(enc))
                    if _sur is None:
                        _sur = ar_surprise(enc.float().cpu().numpy()[:N]); _sur_cache[id(enc)] = _sur
                    # index only into the N audio rows: enc can carry padding beyond N, and an
                    # out-of-range splice shows up much later as an opaque device-side assert
                    _o = np.argsort(_sur[:N]) if len(_sur) >= N else np.argsort(_sur)
                    want('surprise') and rec('surprise', fresh(pf, enc[np.sort(_o[-K:])], tr))
                    want('surprise_inv') and rec('surprise_inv', fresh(pf, enc[np.sort(_o[:K])], tr))
                if want('surprise_itpc') or want('surprise_itpc_inv'):
                    _e = enc.float().cpu().numpy()[:N]
                    if want('surprise_itpc'):
                        _ix = ar_surprise_itpc(_e, K, keep_high=True)
                        rec('surprise_itpc', fresh(pf, enc[np.sort(_ix)], tr))
                    if want('surprise_itpc_inv'):
                        _ix = ar_surprise_itpc(_e, K, keep_high=False)
                        rec('surprise_itpc_inv', fresh(pf, enc[np.sort(_ix)], tr))
                # fastv: observed-attention top-K over first L layers, full N
                want('vad_mk') and rec('vad_mk', fresh(pf, enc[np.sort(np.argsort(energy_score(it['wav'], NV))[-mK:])], tr))
                want('fastv') and rec('fastv', fresh(pf, enc[np.sort(np.argsort(es['fastv'][:NV])[-K:])], tr))
                want('fastv_all') and rec('fastv_all',
                                          fresh(pf, enc[np.sort(np.argsort(es['fastv_all'][:NV])[-K:])], tr))
                want('oracle') and rec('oracle', fresh(pf, enc[np.sort(np.argsort(es['oracle'])[-K:])], tr))
                # HeadRouter (full-N, faithful) + DART redundancy (full-N, attn-free) baselines
                if want('headrouter') and es is not None and 'headrouter' in es:
                    rec('headrouter', fresh(pf, enc[np.sort(np.argsort(es['headrouter'][:NV])[-K:])], tr))
                if es is not None and 'cap' in es:
                    # the same selections, continued from layer L instead of restarted
                    def _rb_cont(score):
                        sel = np.sort(np.argsort(score[:NV])[-K:])   # padding positions s+NV..s+N are dropped
                        kp = list(range(s)) + [s + int(j) for j in sel] + list(range(s + N, es['S']))
                        return ECV.replay_from_L(layers, norm, lm_head, es['cap'][a.L][0], es['cap'][a.L][1],
                                                 a.L, kp, es['S'], 1)[-1]
                    want('fastv_cont') and rec('fastv_cont', _rb_cont(es['fastv']))
                    want('fastv_all_cont') and rec('fastv_all_cont', _rb_cont(es['fastv_all']))
                    want('headrouter_cont') and 'headrouter' in es and rec('headrouter_cont', _rb_cont(es['headrouter']))
                    want('headrouter_uni_cont') and 'headrouter_uni' in es and rec(
                        'headrouter_uni_cont', _rb_cont(es['headrouter_uni']))
                if want('speed'):
                    # input-level baseline: the waveform sped up, pitch kept, until the encoder
                    # emits the budget's speech tokens (within 3%, up to three encodes; WSOLA and the
                    # encoder both round). Voxtral pads to 30-s windows; padding is not speech, so the
                    # budget and the kept tokens count speech tokens only.
                    _nvt = lambda n, w: n_valid_tokens(n, w, a.arch)
                    _nv = _nvt(N, it['wav']); _tgt = min(_nv, K); _f = max(1.0, _nv / K)
                    # At 10x a short clip sped up this far can leave the processor no audio token at all, and
                    # build_seq() then raises (span() finds no placeholder). Such an encode counts as zero
                    # tokens, the solver aims lower, and the last encode that left a token is used.
                    _ok = None; _last_ok = False
                    for _try in range(3):
                        _w2 = _rb_tsm(it['wav'], _f) if _f > 1.0 else it['wav']
                        try:
                            pf2, enc2, tr2, _s2, _c2 = build_seq(proc, thinker, audio_tok, dict(it, wav=_w2), dev, a.arch)
                            _n2 = _nvt(enc2.shape[0], _w2); _ok = (pf2, enc2, tr2, _n2, _f); _last_ok = True
                        except torch.cuda.OutOfMemoryError:
                            raise
                        except Exception as _ex:
                            if _f <= 1.0:
                                raise
                            _n2 = 0; _last_ok = False
                            _rb_spd_empty.setdefault(op, {}).setdefault(ti, []).append(round(float(_f), 4))
                            print(f"  {op} item {ti}: speed-up {_f:.2f}x left no audio token "
                                  f"({str(_ex)[:60]}); aiming lower", flush=True)
                        if _last_ok and (_tgt - max(1, round(0.03 * _tgt)) <= _n2 <= _tgt or _f == 1.0):   # f = 1: nothing to speed up
                            break
                        # the encoder's token count is affine in duration, n = (nv + b) / f - b: solve for b
                        # from this encode, then aim at the target with it
                        _b = min(max((_nv / _f - _n2) / (1.0 - 1.0 / _f), -0.5 * _tgt), 0.5 * _nv)
                        _f = max(1.0, (_nv + _b) / (_tgt + _b))
                    while _ok is None:   # no encode left a token: halve the speed-up until one does
                        _f = max(1.0, _f / 2.0)
                        _w2 = _rb_tsm(it['wav'], _f) if _f > 1.0 else it['wav']
                        try:
                            pf2, enc2, tr2, _s2, _c2 = build_seq(proc, thinker, audio_tok, dict(it, wav=_w2), dev, a.arch)
                            _n2 = _nvt(enc2.shape[0], _w2); _ok = (pf2, enc2, tr2, _n2, _f); _last_ok = True
                        except torch.cuda.OutOfMemoryError:
                            raise
                        except Exception:
                            if _f <= 1.0:
                                raise
                            _rb_spd_empty.setdefault(op, {}).setdefault(ti, []).append(round(float(_f), 4))
                    if not _last_ok:   # the last encode left no token: use the last one that did
                        pf2, enc2, tr2, _n2, _f = _ok
                    _ok = None
                    _n2 = min(_n2, _tgt)
                    _rb_speed.setdefault(op, {})[ti] = [int(N), int(K), int(_nv), int(_n2), round(float(_f), 4)]
                    rec('speed', fresh(pf2, enc2[:_n2], tr2))
                    del pf2, enc2, tr2
                if only_set and 'speed_tri' in only_set and want('speed_tri'):
                    # speed-up composed with Triage: f = min(1.5, c) with c = speech tokens / K,
                    # not tuned; then stage12 on the N3 tokens of the faster waveform (Stage 1 keeps max(K, r1 * N3))
                    _nvt3 = lambda n, w: n_valid_tokens(n, w, a.arch)
                    _f3 = min(1.5, max(1.0, _nvt3(N, it['wav']) / K))   # cap 1.5: speed-up at most 1.5x, the rest of the cut is left to Triage
                    _w3 = _rb_tsm(it['wav'], _f3) if _f3 > 1.0 else it['wav']
                    pf3, enc3, tr3, s3, _c3 = build_seq(proc, thinker, audio_tok, dict(it, wav=_w3), dev, a.arch)
                    N3 = enc3.shape[0]
                    NV3 = n_valid_tokens(N3, _w3, a.arch) if os.environ.get('AA_RB_REALTOK') else N3
                    K3 = min(K, NV3); mK3 = min(NV3, max(K3, int(NV3 * r1)))
                    sc3 = ridge_pred(w, enc3.float().cpu().numpy())
                    idx3 = np.array(sorted(np.argsort(sc3[:NV3])[-mK3:].tolist()))
                    cap3, obs3, conf3 = capture(pf3, enc3, idx3, tr3, s3)
                    S3 = s3 + mK3 + tr3.shape[0]
                    sel3 = np.argsort(conf3 * obs3 + (1 - conf3) * pr(sc3[idx3]))[-K3:]
                    if stage12_mode[0] == 'faithful':
                        kp3 = sorted(list(range(s3)) + [s3 + j for j in sel3.tolist()] + list(range(s3 + mK3, S3)))
                        try:
                            rec('speed_tri', ECV.replay_from_L(layers, norm, lm_head, cap3[a.L][0], cap3[a.L][1], a.L, kp3, S3, 1)[-1])
                        except Exception as rex:
                            _note_fallback('speed_tri', rex, warn=False); stage12_mode[0] = 'reforward'; print(f"  [speed_tri] replay failed ({str(rex)[:60]}); reforward", flush=True)
                    if stage12_mode[0] == 'reforward':
                        rec('speed_tri', fresh(pf3, enc3[np.sort(idx3[sel3])], tr3))
                    _rb_spdtri.setdefault(op, {})[ti] = [int(N), int(K), int(N3), int(mK3), int(K3), round(float(_f3), 4)]
                    del pf3, enc3, tr3, cap3
                want('dart') and rec('dart', fresh(pf, enc[_dart(enc[:NV].float().cpu().numpy(), K)], tr))
                want('dart_rand') and rec('dart_rand',
                    fresh(pf, enc[_dart(enc.float().cpu().numpy(), K, pivot='random')], tr))
                # h2o: keep top-(K-R) by h2o score PLUS last R recent audio indices, R=round(0.2K)
                if want('h2o'):
                    nr = min(K, int(round(0.2 * K))); recent = set(range(N - nr, N))
                    rem = [i for i in np.argsort(es['h2o']).tolist()[::-1] if i not in recent]
                    rec('h2o', fresh(pf, enc[np.array(sorted(list(recent) + rem[:K - nr]))], tr))
                want('snap') and rec('snap', fresh(pf, enc[np.sort(np.argsort(es['snap'])[-K:])], tr))
                # stage1: prior top-K
                want('stage1') and rec('stage1', fresh(pf, enc[np.sort(np.argsort(sc[:NV])[-K:])], tr))
                # bin coverage on MCQ: best prior score in each of K equal time bins
                # Voxtral pads every clip to whole 30-s windows: bin over the speech span only
                # (asr_full_matrix._strat_valid / n_valid_tokens)
                want('s1_cov') and rec('s1_cov', fresh(pf, enc[np.sort(_strat_valid(sc, K, n_valid_tokens(N, it['wav'], a.arch)))], tr))
                # stage1hr: identical, but the prior was fit to the no-RoPE target
                if wha is not None and (want('stage1hrall') or want('s12hrall_prior') or want('headrouter_all')):
                    hraN = (es or {}).get('hr_all')
                    want('headrouter_all') and hraN is not None and rec(
                        'headrouter_all', fresh(pf, enc[np.sort(np.argsort(hraN)[-K:])], tr))
                    scha = ridge_pred(wha, enc.float().cpu().numpy())
                    want('stage1hrall') and rec('stage1hrall', fresh(pf, enc[np.sort(np.argsort(scha)[-K:])], tr))
                    if want('s12hrall_prior'):
                        idx1a = np.array(sorted(np.argsort(scha)[-mK:].tolist()))
                        _, obsa, confa = capture(pf, enc, idx1a, tr, s)
                        hrsa = _headrouter_score(mK, s) if _HR else None
                        sca = confa * (pr(hrsa) if hrsa is not None else obsa) + (1 - confa) * pr(scha[idx1a])
                        rec('s12hrall_prior', fresh(pf, enc[np.sort(idx1a[np.argsort(sca)[-K:]])], tr))
                if whr is not None and (want('stage1hr') or want('s12hr_prior')):
                    schr = ridge_pred(whr, enc.float().cpu().numpy())
                    want('stage1hr') and rec('stage1hr', fresh(pf, enc[np.sort(np.argsort(schr)[-K:])], tr))
                    S2X = ('s12hr_energy', 's12hr_novelty', 's12hr_surprise')
                    if want('s12hr_prior') or any(want(c) for c in S2X):
                        idx1h = np.array(sorted(np.argsort(schr)[-mK:].tolist()))
                        _, obsh, confh = capture(pf, enc, idx1h, tr, s)
                        hrsh = _headrouter_score(mK, s) if _HR else None
                        prkh = pr(schr[idx1h])
                        sch = confh * (pr(hrsh) if hrsh is not None else obsh) + (1 - confh) * prkh
                        want('s12hr_prior') and rec('s12hr_prior',
                                                    fresh(pf, enc[np.sort(idx1h[np.argsort(sch)[-K:]])], tr))
                        # S2X arms: each extra signal is injected into the Stage-2 shortlist score, to test
                        # whether it helps inside Stage-2.
                        if any(want(c) for c in S2X):
                            encnp = enc.float().cpu().numpy()
                            wavx = np.asarray(it['wav'], np.float32)
                            b0 = (np.arange(N) * len(wavx) / N).astype(int)
                            b1 = ((np.arange(N) + 1) * len(wavx) / N).astype(int)
                            extra = {
                                's12hr_energy': np.array([float(np.sqrt(np.mean(wavx[u:v] ** 2) + 1e-12))
                                                          for u, v in zip(b0, b1)]),
                                's12hr_novelty': np.r_[0.0, np.linalg.norm(np.diff(encnp, axis=0), axis=1)],
                                's12hr_surprise': np.linalg.norm(
                                    encnp - np.concatenate([np.zeros((2, encnp.shape[1])), encnp[:-2]], 0), axis=1),
                            }
                            for c in S2X:
                                if not want(c): continue
                                sx = 0.75 * pr(sch) + 0.25 * pr(extra[c][idx1h])
                                rec(c, fresh(pf, enc[np.sort(idx1h[np.argsort(sx)[-K:]])], tr))
                # nocut: prior top-mK shortlist
                idx1 = np.array(sorted(np.argsort(sc[:NV])[-mK:].tolist()))   # NV = N unless AA_RB_REALTOK
                want('nocut') and rec('nocut', fresh(pf, enc[idx1], tr))
                # shortlist forward (needed only if a shortlist-survivor method is wanted)
                if any(want(c) for c in ('stage12', 'fastv_mk', 'stage12hr', 's12_hrprec', 's12_efix', 's12_evac', 's12_tsmooth', 'randmk_obs', 'randmk_prec', 's12_pool25', 's12_pool12', 's1_pool25', 's12_adapt', 's12_adaptv', 's12_cov', 's12_hrprec_cov')):
                    cap, obs, conf = capture(pf, enc, idx1, tr, s)
                    hr_short = _headrouter_score(mK, s) if (_HR and (want('stage12hr') or want('s12_hrprec') or want('s12_hrprec_cov'))) else None
                    S = s + mK + tlen; prk = pr(sc[idx1]); al = conf; score = al * obs + (1 - al) * prk
                    def _strat_pos(sco):
                        """Positions of the best-scoring shortlist token in each of K time bins.

                        On ASR this recovers most of DART's gentle-budget advantage, which comes
                        from spreading the budget rather than from any importance signal (DART
                        reads none). Whether the same holds on MCQ is not obvious -- an answer
                        usually lives in part of the clip, so forcing a token per bin may spend
                        budget on regions that carry nothing -- which is why it is measured
                        rather than assumed. idx1 is sorted into time order first; it is not
                        guaranteed sorted by construction.
                        """
                        order = np.argsort(idx1)
                        m = len(order)
                        if K >= m:
                            return np.arange(m)
                        edges = np.linspace(0, m, K + 1).astype(int)
                        out = []
                        for _a, _b in zip(edges[:-1], edges[1:]):
                            if _b > _a:
                                seg = order[_a:_b]
                                out.append(int(seg[int(np.argmax(sco[seg]))]))
                        if len(out) < K:
                            used = set(out)
                            for j in np.argsort(sco)[::-1]:
                                if int(j) not in used:
                                    out.append(int(j)); used.add(int(j))
                                if len(out) == K:
                                    break
                        return np.array(sorted(out))

                    def _selrep(nm, sco, cover=False):
                        sl = _strat_pos(sco) if cover else np.argsort(sco)[-K:]
                        if stage12_mode[0] == 'faithful':
                            kp = sorted(list(range(s)) + [s + j for j in sl.tolist()] + list(range(s + mK, S)))
                            try:
                                rec(nm, ECV.replay_from_L(layers, norm, lm_head, cap[a.L][0], cap[a.L][1], a.L, kp, S, 1)[-1]); return
                            except Exception as _rex:
                                _note_fallback(nm, _rex)
                        rec(nm, fresh(pf, enc[np.sort(idx1[sl])], tr))
                    if want('s12_adapt') or want('s12_adaptv'):
                        # per-region keep/pool/drop; sc is the full-N prior, score the PREC rank
                        _full_sc = pr(sc)
                        _sel = idx1[np.argsort(score)[-K:]]
                        if want('s12_adapt'):
                            rec('s12_adapt', fresh(pf, adaptive_keep_pool(
                                enc, _full_sc, _sel, K, max(1, K // 4)), tr))
                        if want('s12_adaptv'):
                            _B = adaptive_pool_budget(enc, _full_sc, _sel, K)
                            rec('s12_adaptv', fresh(pf, adaptive_keep_pool(
                                enc, _full_sc, _sel, K, _B), tr))
                    if want('s12_pool25') or want('s12_pool12') or want('s1_pool25'):
                        # iso-cost: spend part of the K budget on a pooled summary of what we drop
                        for _nm, _sc, _frac in (('s12_pool25', score, 4), ('s12_pool12', score, 8),
                                                ('s1_pool25', prk, 4)):
                            if not want(_nm):
                                continue
                            _sel = idx1[np.argsort(_sc)[-K:]]
                            _tok, _ = select_plus_pool(enc, _sel, K, max(1, K // _frac))
                            rec(_nm, fresh(pf, _tok, tr))
                    if want('stage12'):   # PREC (expensive replay); skip via --only to keep the existing value
                        ssel = np.argsort(score)[-K:]
                        if stage12_mode[0] == 'faithful':
                            keep = sorted(list(range(s)) + [s + j for j in ssel.tolist()] + list(range(s + mK, S)))
                            try:
                                rec('stage12', ECV.replay_from_L(layers, norm, lm_head, cap[a.L][0], cap[a.L][1], a.L, keep, S, 1)[-1])
                            except Exception as rex:
                                _note_fallback('stage12', rex, warn=False); stage12_mode[0] = 'reforward'; print(f"  [stage12] replay failed ({str(rex)[:60]}); reforward", flush=True)
                        if stage12_mode[0] == 'reforward':
                            rec('stage12', fresh(pf, enc[np.sort(idx1[ssel])], tr))
                    want('fastv_mk') and _selrep('fastv_mk', obs)              # FastV-on-shortlist (naive obs)
                    # --- Orthogonalized PREC: use the prior as a NULL MODEL for the observation
                    # instead of averaging with it. obs and prior are correlated (much of the
                    # early attention IS the query-agnostic importance the prior predicts), so a
                    # convex blend double-counts the prior and adds little on a clean shortlist.
                    # Regressing obs on the prior within the shortlist and keeping the residual
                    # isolates the part of the early attention the QUERY explains. Cost: one
                    # 2-parameter least squares per clip, no extra forward. (LongLLMLingua makes
                    # the same contrastive move for text: relevance = how much the question
                    # changes the score, not the score.)
                    if want('prec_orth') or want('prec_orth1'):
                        _v = float(np.var(prk))
                        if _v < 1e-12:
                            _rsd = obs                      # degenerate shortlist: nothing to remove
                        else:
                            _b = float(np.cov(prk, obs, bias=True)[0, 1] / _v)
                            _a0 = float(obs.mean() - _b * prk.mean())
                            _rsd = pr(obs - (_b * prk + _a0))
                        # same rule as PREC, only the observation is residualized -> isolates the
                        # orthogonalization from every other difference
                        want('prec_orth') and _selrep('prec_orth', al * _rsd + (1 - al) * prk)
                        # parameter-free additive decomposition: prior + query-specific remainder
                        want('prec_orth1') and _selrep('prec_orth1', prk + _rsd)
                    (want('stage12hr') and hr_short is not None) and _selrep('stage12hr', hr_short)  # OUR S2: de-biased obs
                    want('s12_cov') and _selrep('s12_cov', score, cover=True)
                    (want('s12_hrprec_cov') and hr_short is not None) and _selrep(
                        's12_hrprec_cov', al * pr(hr_short) + (1 - al) * prk, cover=True)
                    (want('s12_hrprec') and hr_short is not None) and _selrep('s12_hrprec', al * pr(hr_short) + (1 - al) * prk)  # PREC on HR-debiased obs + prior fallback
                # --- 2x2 control: does the PRIOR'S shortlist make Stage-2 work, or would any
                # shortlist of the same size do? The same rules on a RANDOM pool of the SAME size mK
                # separate the two: if the prior term is what rescues a dirty pool, PREC should hold up
                # there while observed-only collapses.
                if want('randmk_obs') or want('randmk_prec'):
                    ridx = np.array(sorted(rng.permutation(N)[:mK].tolist()))
                    rcap, robs, rconf = capture(pf, enc, ridx, tr, s)
                    RS = s + mK + tlen; rprk = pr(sc[ridx])
                    def _selrep_r(nm, sco):
                        sl = np.argsort(sco)[-K:]
                        if stage12_mode[0] == 'faithful':
                            kp = sorted(list(range(s)) + [s + j for j in sl.tolist()] + list(range(s + mK, RS)))
                            try:
                                rec(nm, ECV.replay_from_L(layers, norm, lm_head, rcap[a.L][0], rcap[a.L][1], a.L, kp, RS, 1)[-1]); return
                            except Exception as _rex:
                                _note_fallback(nm, _rex)
                        rec(nm, fresh(pf, enc[np.sort(ridx[sl])], tr))
                    want('randmk_obs') and _selrep_r('randmk_obs', robs)
                    want('randmk_prec') and _selrep_r('randmk_prec', rconf * robs + (1 - rconf) * rprk)
                # run whenever requested: the shortlist block above ran for these arms (score, obs, prk, al, _selrep)
                if want('s12_efix') or want('s12_evac'):
                    en = pr(energy_score(it['wav'], N)[idx1])
                    want('s12_efix') and _selrep('s12_efix', 0.7 * score + 0.3 * en)
                    want('s12_evac') and _selrep('s12_evac', al * obs + (1 - al) * (0.5 * prk + 0.5 * en))
                if want('s12_tsmooth'):   # temporal-denoised obs: prior-peak survives if its neighbors are high-obs
                    Wt = a.tsmooth_w   # its own name: W is the SnapKV/H2O window
                    obs_sm = np.array([obs[np.abs(idx1 - idx1[j]) <= Wt].mean() for j in range(mK)])
                    _selrep('s12_tsmooth', al * pr(obs_sm) + (1 - al) * prk)
                _rb_mode_n[stage12_mode[0]] += 1
                nseen += 1; n_oom_run[0] = 0
                if nseen % CKPT_EVERY == 0:
                    _flush_ckpt(op, peritem)
                    print(f"  {op} {nseen}/{_eval_target} [ckpt]", flush=True)
            except torch.cuda.OutOfMemoryError:
                # Never skip silently: count and print OOMs.
                n_oom[0] += 1; n_oom_run[0] += 1
                if n_oom[0] <= 3 or n_oom[0] % 25 == 0:
                    print(f"  {op} item {ti} OOM (N={locals().get('N', '?')}) "
                          f"[{n_oom[0]} so far, {n_oom_run[0]} in a row]", flush=True)
                # One oversized clip must not poison every clip after it: the failed forward's
                # per-layer Q/K stay in the hook capture, and empty_cache() cannot free memory
                # that is still referenced. Drop the references first.
                try:
                    _CAPS.clear()
                except Exception:
                    pass
                escache.pop(ti, None)
                _gc.collect(); torch.cuda.empty_cache()
                # This many OOMs in a row is not bad luck, it is a dead allocator.  Die loudly
                # rather than emit a partial cell that reads like a finished one.
                if n_oom_run[0] >= OOM_RUN_ABORT:
                    raise RuntimeError(
                        f"aborting {op}: {n_oom_run[0]} consecutive OOMs after item {ti} "
                        f"(scored {nseen}/{len(test)}) -- allocator poisoned, cell would be partial")
                continue
            except Exception as ex:
                torch.cuda.empty_cache(); print(f"  {op} item {ti} err {str(ex)[:120]}", flush=True)

        _flush_ckpt(op, peritem)

        def ms(v):
            v = np.array(v); return float(v.mean()), float(v.std() / max(len(v) ** 0.5, 1))
        out_peritem = {c: peritem[c] for c in CFG if peritem[c]}
        if n_oom[0]:
            print(f"  WARNING: {n_oom[0]}/{len(test)} items skipped by OOM -- lower "
                  f"--max_sec or the cell is not comparable", flush=True)
        print(f"\n==== ABLATION {a.bench} :: {op} r1={r1} r2={r2} (n={nseen}) ====")
        os.makedirs(RESULTS_DIR, exist_ok=True)
        fn = f"{RESULTS_DIR}/ablnamed_{a.arch}_{a.bench}{a.out_tag}.json"
        # --only mode: MERGE new methods into existing file (keep the existing full/fastv/stage12/oracle);
        # full mode: fresh 'out' with all methods.
        if only_set and os.path.exists(fn):
            out = json.load(open(fn))
        out.setdefault('grid', {}).setdefault(op, {})
        for c in CFG:
            if only_set and not want(c):
                continue  # do not overwrite methods we did not compute
            am, ase = ms(res[c]['acc']); fm, _ = ms(res[c]['fid'])
            print(f"  {c:8s} acc {am:.3f}±{ase:.3f}  fid {fm:.3f}")
            out['grid'][op][c] = {'acc': am, 'acc_se': ase, 'fid': fm, 'n': nseen}
        # Record what was ACTUALLY scored, not what was requested: long clips can OOM and be
        # skipped, and `n_eval` in meta is the request.
        if n_toolong[0]:
            out.setdefault('n_skipped_too_long', {})[op] = int(n_toolong[0])
            print(f"  NOTE: {n_toolong[0]} clips skipped for exceeding --max_tok {a.max_tok}",
                  flush=True)
        out.setdefault('n_scored', {})[op] = int(nseen)
        # Per-arm count too: nseen is the loop counter, so record what each arm actually produced
        # and flag any requested arm that produced nothing.
        _per_arm = {c: len(res[c]['acc']) for c in CFG if (not only_set) or want(c)}
        out.setdefault('n_scored_per_arm', {})[op] = _per_arm
        _empty = sorted(c for c, v in _per_arm.items() if v == 0)
        if _empty:
            out.setdefault('INVALID_EMPTY_ARMS', {})[op] = _empty
            print(f'  WARNING: requested arms produced NO items for op={op}: {_empty}', flush=True)
        out.setdefault('n_target', a.n_test)
        if int(nseen) != int(a.n_test):
            out.setdefault('INVALID_RAGGED_N', {})[op] = f'{int(nseen)} of {a.n_test}'
            print(f"  WARNING: scored {nseen}/{a.n_test} items for op={op} -- flagged INVALID", flush=True)
        out['stage12_mode'] = stage12_mode[0]; out['arch'] = a.arch
        out['meta']['replay_fallbacks'] = dict(_rb_fallback)
        out['meta']['stage12_mode_counts'] = dict(_rb_mode_n)
        if _rb_spd_empty.get(op):   # speed-ups that left no audio token (the solver then aimed lower)
            out.setdefault('rb_speed_empty', {})[op] = {str(k): v for k, v in _rb_spd_empty[op].items()}
        if _rb_speed.get(op):   # per item: N, K, [speech tokens,] tokens kept, speed-up
            out.setdefault('rb_speed', {})[op] = {str(k): v for k, v in _rb_speed[op].items()}
        if _rb_spdtri.get(op):   # per item: N, K, N3, mK3, K3, f
            out.setdefault('rb_speed_tri', {})[op] = {str(k): v for k, v in _rb_spdtri[op].items()}
        out.setdefault('peritem', {})[op] = {c: {str(k): v for k, v in d.items()}
                                             for c, d in out_peritem.items()}
        if not out['meta']['split_ok']:
            out['INVALID'] = ('split does not meet the standard: '
                              f"n_fit={out['meta']['n_fit']} (expected "
                              f"{out['meta']['fit_n_expected']}), eval reserve "
                              f"{out['meta']['n_eval']} (needs >= {out['meta']['eval_n_expected']})")
            print('WARNING: ' + out['INVALID'], flush=True)
        json.dump(out, open(fn, 'w'), indent=2); print(f"  [saved partial: {list(out['grid'])}]", flush=True)
    if all(len(ckpt.get(o, {}).get('full', {})) >= _eval_target for o in ops):   # eval target, not the 2x reserve
        try:
            os.remove(ckpt_fn)
        except OSError:
            pass
    print(f"stage12_mode = {stage12_mode[0]}")
    print(f"saved {fn}")


if __name__ == '__main__':
    main()
