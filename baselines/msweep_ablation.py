"""Stage decomposition at the DEPLOYED two-ratio operating points (L=2, PREC fusion).

For each benchmark at the operating points given by --ops, reports the deployed pipeline against its stages:
  full        : no compression (upper bound)
  random      : content-blind top-K, two draws per item; grid 'acc' averages both draws,
                but peritem (which the tables are built from) keeps the second draw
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
from model_loader import load_thinker
from probe_learnability import ridge_fit, ridge_pred
from ibm_baselines import uniform_pool
import early_cut_validate as ECV
from msweep_mcq import (load_race, load_mmsu, load_dream, build_seq,
                        observed_g, check_split, standard_split, run_meta)

RESULTS_DIR = os.environ.get("RESULTS_DIR", "./audio_attn/results")
LOADERS = {'race': load_race, 'mmsu': load_mmsu, 'dream': load_dream}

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

    Adapted, not DART's exact setup: pivot='knorm' takes the 8 tokens with the largest L1 norm of
    the encoder states, i.e. DART's key-norm pivot moved before the language model (no keys
    exist there). DART reports that random pivots cost only ~1.2% and that >=20 pivots degrade
    the method toward importance-based selection; pivot='random' is that variant.
    Tokens are then kept in order of LOWEST cosine similarity to any pivot; pivots are always kept.
    """
    N = ef.shape[0]
    if K >= N: return np.arange(N)
    X = ef / (np.linalg.norm(ef, axis=1, keepdims=True) + 1e-9)
    npiv = min(npiv, max(1, N // 2))
    if pivot == 'random':
        piv = np.random.default_rng(seed).permutation(N)[:npiv]
    else:                                    # default: largest L1 norm of the encoder states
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

    Returns the token sequence in chronological order. `cap` is unused here (kept for call
    compatibility); the cap on the pooled budget is applied in adaptive_pool_budget.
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
    """One eager forward over [pf, enc, tr]; return per-audio-token importance scores, all from
    the SAME forward and summed over heads and layers:
      oracle : attention onto audio from the last g_last prompt rows (the chat-template tail,
               e.g. "<|im_end|>", "<|im_start|>assistant"), all layers;
      fastv  : the same rows, first Lcut layers only; fastv_all: all rows, first Lcut layers;
      h2o    : attention onto audio from all rows, all layers;
      snap   : SnapKV-style, mean over the last W query rows, all layers, then a moving average
               with kernel 7 along the audio axis."""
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

    The last 8 rows of a chat template are boilerplate
    ("<|im_end|>", "<|im_start|>", "assistant", newlines) -- no question content at all. 'audio'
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
    original target g is defined (all-layer attention mass), so the two form a target ablation.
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
    p.add_argument('--only', default='', help='comma list of methods to compute (skip forwards for the rest, keep existing results). e.g. headrouter,dart,stage12hr,fastv_mk')
    p.add_argument('--prior_npy', default='',
                   help='load a frozen Stage-1 prior instead of refitting one here. Any path to a '
                        '1-D float .npy [w; b] of the right width is accepted. Deployed '
                        'MCQ setting: one universal prior per model, so every table shares the '
                        'same Stage-1 and (via FIT_N) the same eval clips.')
    p.add_argument('--prior_target', default='audio', choices=('audio',),
                   help="what Stage-1 regresses onto: 'audio' = attention among AUDIO rows only, "
                        "which is query-agnostic like the predictor itself.")
    p.add_argument('--out_tag', default='', help='suffix for the results filename (an existing file is not overwritten). '
                   'NOTE: the checkpoint is keyed by this tag, so reusing a tag RESUMES that run '
                   'instead of recomputing it. Pass --fresh to start over.')
    p.add_argument('--fresh', action='store_true',
                   help='ignore and overwrite any checkpoint for this --out_tag: compute every item '
                        'from scratch. Default is to resume, which is announced loudly at startup.')
    p.add_argument('--tsmooth_w', type=int, default=3, help='temporal window (token positions) for s12_tsmooth obs smoothing')
    a = p.parse_args()
    check_split(a.bench, a.n_train, a.n_test)
    rng = np.random.default_rng(0); dev = a.device
    only_set = set(x.strip() for x in a.only.split(',') if x.strip()) or None
    want = lambda c: (only_set is None) or (c in only_set)

    proc, thinker, audio_tok = load_thinker(a.model_id, a.arch, dev, attn='eager')
    core, layers, norm, lm_head = ECV.get_core(thinker); nlayers = len(layers)
    _CAPS = {}                                  # per-layer Q/K for the all-layer no-RoPE target
    def _mkcap(li, which):
        def h(_m, _i, o): _CAPS.setdefault(li, {})[which] = o.detach()
        return h
    for _li, _lay in enumerate(layers):
        _lay.self_attn.q_proj.register_forward_hook(_mkcap(_li, 'q'))
        _lay.self_attn.k_proj.register_forward_hook(_mkcap(_li, 'k'))
    _ALLL = list(range(nlayers)); _HRQ = None
    # HeadRouter setup (optional): needs hr_cfg/ with routing.json + {semantic,uniform,acoustic}.json
    _hrdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hr_cfg')
    if os.path.isdir(_hrdir):
        import json as _json
        _R = _json.load(open(os.path.join(_hrdir, 'routing.json')))
        HLi = min(1, len(layers) - 1); qpj = layers[HLi].self_attn.q_proj; kpj = layers[HLi].self_attn.k_proj
        Dq = qpj.out_features; Dk = kpj.out_features; hd = getattr(thinker.config, 'head_dim', None)
        if not hd:
            for c in [thinker.config] + [getattr(thinker.config, x) for x in dir(thinker.config) if x.endswith('config')]:
                nh = getattr(c, 'num_attention_heads', None)
                if nh and Dq % nh == 0: hd = Dq // nh; break
        hd = hd or 128   # last resort when neither head_dim nor a divisible head count is found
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
    # msweep_mcq.standard_split is THE split for every MCQ number: FIT_N[bench] clips fit Stage-1,
    # EVAL_N are scored, and any clip whose AUDIO was used for the fit is dropped from eval -- DREAM
    # and RACE reuse one recording across several questions, so an index-based split alone does not
    # guarantee audio-level disjointness.
    train, test = standard_split(a.bench, a.data_root, LOADERS)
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
    ops = {}
    if a.ops.strip():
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

    # Two priors from the same forwards. `w` predicts raw all-layer attention g (the original
    # recipe); `whr` predicts the layer-1 no-RoPE debiased score, i.e. it distils the observed
    # selector into a pre-thinker predictor. Both targets are label-free.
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
    # w_g is fit to observed_g: all-layer attention onto audio from the last g_last prompt
    # rows, which are the chat-template tail, not question text.
    # The deployed Stage-1 target is the audio-row one; w_g (the all-layer read that also
    # feeds Stage-2's observed signal) is the fallback if the row target could not be built.
    w = W_row['audio'] if W_row.get('audio') is not None else w_g
    if a.prior_npy:
        # Any path is accepted; the array itself is validated: it must exist, load, and be a 1-D float [w; b]. Its length
        # is also checked against the local fit's when there was one -- under AA_SKIP_LOCAL_FIT=1
        # there is no local w to compare against, and a width mismatch surfaces at ridge_pred.
        if not os.path.isfile(a.prior_npy):
            raise SystemExit(f'[prior] {a.prior_npy}: no such file')
        try:
            w_frozen = np.asarray(np.load(a.prior_npy))
        except Exception as ex:
            raise SystemExit(f'[prior] {a.prior_npy}: not a readable .npy ({str(ex)[:120]})')
        if w_frozen.ndim != 1 or not np.issubdtype(w_frozen.dtype, np.floating):
            raise SystemExit(f'[prior] {a.prior_npy}: expected a 1-D float vector [w; b], got '
                             f'shape {tuple(w_frozen.shape)} dtype {w_frozen.dtype}')
        if w is not None and int(np.asarray(w).shape[0]) != int(w_frozen.shape[0]):
            raise SystemExit(f'[prior] {a.prior_npy}: D+1={w_frozen.shape[0]} but this model fits '
                             f'D+1={int(np.asarray(w).shape[0])} -- prior is for another encoder')
        w = w_frozen
        print(f'Stage-1 prior = FROZEN {a.prior_npy} (D+1={w_frozen.shape[0]}, '
              f'local fit ignored)', flush=True)
    else:
        print('Stage-1 prior target = %s (fit locally)' % a.prior_target, flush=True)
    wha = ridge_fit(np.concatenate(Xtr), np.concatenate(yha)) if len(yha) == len(Xtr) and yha else None
    print(f"prior trained on {len(Xtr)} clips (no-RoPE-target prior: {'yes' if whr is not None else 'no'})", flush=True)

    @torch.no_grad()
    def fresh(pf, sel_enc, tr):
        seq = torch.cat([pf, sel_enc, tr], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        return thinker(inputs_embeds=seq, attention_mask=am, use_cache=False, return_dict=True).logits[0, -1]

    @torch.no_grad()
    def capture(pf, enc, idx1, tr, s):
        mK = len(idx1)
        seq = torch.cat([pf, enc[idx1], tr], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        with ECV.LayerCapture(layers) as capt:
            out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                          output_attentions=True, return_dict=True)
        cap = capt.cap; H = out.attentions[0].shape[1]
        cum = np.zeros((H, mK))
        # Which query rows Stage-2 observes. 'last8' reads the trailing g_last positions, which
        # on a chat template are boilerplate ('<|im_end|>', 'assistant', ...); 'text' reads every
        # prompt row after the audio span; 'all' reads every row.
        qrow = slice(None, None) if a.obs_rows == 'all' else (
            slice(s + mK, None) if a.obs_rows == 'text' else slice(-a.g_last, None))
        for l in range(a.L):
            cum += out.attentions[l][0, :, qrow, s:s + mK].sum(dim=1).float().cpu().numpy()
        obs = pr(cum.sum(0)); conf = pr(cum.mean(0) / (cum.std(0) + 1e-8))
        return cap, obs, conf

    _sur_cache = {}   # one ridge-AR solve per clip, reused across keep budgets
    CFG = ['full', 'random', 'random_mk', 'pool', 'pool_mk', 'vad', 'vad_mk', 'fastv', 'fastv_mk', 'oracle', 'stage1', 'stage12', 'stage12hr', 's12_hrprec', 's12_efix', 's12_evac', 's12_tsmooth', 'nocut', 'h2o', 'snap', 'headrouter', 'dart', 'fastv_all', 'dart_rand', 'stage1hr', 's12hr_prior', 'stage1hrall', 's12hrall_prior', 'randmk_obs', 'randmk_prec', 'surprise', 'surprise_inv', 'surprise_itpc', 'surprise_itpc_inv', 'prec_orth', 'prec_orth1', 'headrouter_all', 's12hr_energy', 's12hr_novelty', 's12hr_surprise', 's12_pool25', 's12_pool12', 's1_pool25', 's12_adapt', 's12_adaptv', 's12_cov', 's12_hrprec_cov']
    W = 32  # SnapKV observation window: the last W query rows (used by snap only; h2o's
            # recency window is R = round(0.2*K) audio tokens, set at the h2o arm)
    out = {'bench': a.bench, 'ops': ops, 'L': a.L, 'grid': {}}
    out['meta'] = run_meta(a, train, test)
    escache = {}  # per-item {oracle,h2o,snap} scores from ONE forward (shared across ops)
    # Faithful capture-replay is the deployed pipeline (shortlist mK through layers 1..L still
    # shapes the survivors via attention, then cut to K at L). Replay matches a full forward
    # bit-exactly on qwen2_5 and qwen3 MoE (early_cut_validate --selfcheck, transformers 4.57).
    # reforward stays ONLY as a genuine try/except fallback if a replay ever raises; it is NOT
    # the pipeline (it reruns just the final K from scratch, dropping the mK-through-early-layers
    # context) and understates stage12. stage1/oracle/pool/random/h2o/snap use fresh().
    stage12_mode = ['faithful']
    # Per-arm count of _selrep/_selrep_r calls whose replay raised and fell back to a fresh
    # forward on the K kept tokens; written to out['meta']['replay_fallbacks'].
    replay_fb = {}

    def _note_fallback(nm, ex):
        replay_fb[nm] = replay_fb.get(nm, 0) + 1
        if replay_fb[nm] == 1:
            print(f"  WARNING [{nm}] replay failed ({str(ex)[:60]}); falling back to a fresh "
                  f"forward on the kept tokens (counted in meta.replay_fallbacks)", flush=True)
    # ---- checkpoint / resume -------------------------------------------------------------
    # Per-item scores are flushed every CKPT_EVERY items; on restart the finished
    # items are reloaded and skipped, so a run can be resumed as many times as it takes. The
    # checkpoint is keyed by --out_tag; resuming is the default and is announced loudly below,
    # and --fresh ignores the checkpoint and recomputes everything.
    OOM_RUN_ABORT = 20   # consecutive OOMs that mean the run is poisoned, not unlucky
    CKPT_EVERY = 20
    _out_fn = f"{RESULTS_DIR}/ablnamed_{a.arch}_{a.bench}{a.out_tag}.json"
    ckpt_fn = _out_fn.replace('.json', '_ckpt.json')   # fn itself is only bound later
    ckpt = {}
    if os.path.exists(ckpt_fn) and a.fresh:
        # --fresh: the checkpoint is ignored and the first flush overwrites it.
        print('=' * 78, flush=True)
        print(f'*** --fresh: IGNORING the checkpoint at {ckpt_fn}', flush=True)
        print('*** every item will be recomputed and this file will be overwritten.', flush=True)
        print('=' * 78, flush=True)
    elif os.path.exists(ckpt_fn):
        try:
            ckpt = json.load(open(ckpt_fn))
            done_n = {k: len(v.get('full', {})) for k, v in ckpt.items()}
            # Loud on purpose: the checkpoint is keyed by --out_tag, so reusing a tag resumes an
            # earlier run instead of computing anything.
            print('=' * 78, flush=True)
            print('*** RESUMING from a checkpoint -- not computing these items again.', flush=True)
            print(f'***   checkpoint : {ckpt_fn}', flush=True)
            print(f'***   out_tag    : {a.out_tag!r}', flush=True)
            print(f'***   items done : {done_n}   (per operating point)', flush=True)
            print('***   pass --fresh (or a new --out_tag) to recompute from scratch.', flush=True)
            print('=' * 78, flush=True)
        except Exception as ex:
            print(f'checkpoint unreadable ({str(ex)[:60]}), starting fresh', flush=True)
    else:
        print(f'no checkpoint at {ckpt_fn}: computing every item', flush=True)

    def _flush_ckpt(op, peritem):
        ckpt[op] = {c: {str(k): v for k, v in d.items()} for c, d in peritem.items() if d}
        tmp = ckpt_fn + '.tmp'
        json.dump(ckpt, open(tmp, 'w'))
        os.replace(tmp, ckpt_fn)        # atomic: a kill mid-write must not corrupt the file

    for op, (r1, r2) in ops.items():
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
                full_p = choice_p(fresh(pf, enc, tr), cids); fa = int(full_p.argmax())
                def rec(c, lg):
                    pp = choice_p(lg, cids); pa = int(pp.argmax())
                    ok = 1.0 if letters[pa] == it['gold'] else 0.0
                    res[c]['acc'].append(ok); res[c]['fid'].append(float(pp[fa]))
                    peritem[c][ti] = ok      # paired comparisons need per-item outcomes
                want('full') and rec('full', fresh(pf, enc, tr))
                if want('random'):
                    # two draws: res['random']['acc'] (the grid mean) gets both, peritem keeps the
                    # second, since rec() overwrites peritem[c][ti]; tables are built from peritem
                    for _ in range(2):
                        sel = np.sort(rng.permutation(N)[:K]); rec('random', fresh(pf, enc[sel], tr))
                # audio-only baselines ALSO at the shortlist budget mK (N->mK, fair vs Stage-1 shortlist)
                want('random_mk') and rec('random_mk', fresh(pf, enc[np.sort(rng.permutation(N)[:mK])], tr))
                want('pool') and rec('pool', fresh(pf, uniform_pool(enc, K).to(enc.dtype), tr))
                want('pool_mk') and rec('pool_mk', fresh(pf, uniform_pool(enc, mK).to(enc.dtype), tr))
                # one forward -> oracle/h2o/snap/fastv/headrouter scores; needed if any score-based method wanted
                need_es = any(want(c) for c in ('fastv', 'fastv_all', 'oracle', 'h2o', 'snap',
                                                'headrouter', 'headrouter_all'))
                es = None
                if need_es:
                    if ti not in escache:
                        escache[ti] = evict_scores(thinker, pf, enc, tr, s, a.g_last, W, dev, Lcut=a.L)
                        # read the all-layer no-RoPE score from THAT full-N forward: every later
                        # fresh() call overwrites the per-layer Q/K hooks with a shorter sequence.
                        if _HRQ is not None:
                            escache[ti]['hr_all'] = _hr_all_torch(_CAPS, N, s, _HRQ[0], _HRQ[1], _HRQ[2], _ALLL)
                    es = escache[ti]
                # vad: RMS-energy top-K (energy-based VAD; the Silero VAD baseline is vadnn)
                want('vad') and rec('vad', fresh(pf, enc[np.sort(np.argsort(energy_score(it['wav'], N))[-K:])], tr))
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
                want('vad_mk') and rec('vad_mk', fresh(pf, enc[np.sort(np.argsort(energy_score(it['wav'], N))[-mK:])], tr))
                # fastv: top-K by the first-L-layer attention from the last g_last rows (full N);
                # the K kept tokens are re-run from layer 0 (fresh). The
                # variant that continues from layer L is fastv_cont (experiments/overlay).
                want('fastv') and rec('fastv', fresh(pf, enc[np.sort(np.argsort(es['fastv'])[-K:])], tr))
                want('fastv_all') and rec('fastv_all',
                                          fresh(pf, enc[np.sort(np.argsort(es['fastv_all'])[-K:])], tr))
                # oracle: top-K by all-layer attention from the last g_last rows (chat-template tail)
                want('oracle') and rec('oracle', fresh(pf, enc[np.sort(np.argsort(es['oracle'])[-K:])], tr))
                # HeadRouter (full-N, faithful) + DART redundancy (full-N, attn-free) baselines
                if want('headrouter') and es is not None and 'headrouter' in es:
                    rec('headrouter', fresh(pf, enc[np.sort(np.argsort(es['headrouter'])[-K:])], tr))
                want('dart') and rec('dart', fresh(pf, enc[_dart(enc.float().cpu().numpy(), K)], tr))
                want('dart_rand') and rec('dart_rand',
                    fresh(pf, enc[_dart(enc.float().cpu().numpy(), K, pivot='random')], tr))
                # h2o: keep the last R audio tokens (R = round(0.2*K), capped at K) plus the top
                # K-R of the rest by h2o score
                if want('h2o'):
                    nr = min(K, int(round(0.2 * K))); recent = set(range(N - nr, N))
                    rem = [i for i in np.argsort(es['h2o']).tolist()[::-1] if i not in recent]
                    rec('h2o', fresh(pf, enc[np.array(sorted(list(recent) + rem[:K - nr]))], tr))
                want('snap') and rec('snap', fresh(pf, enc[np.sort(np.argsort(es['snap'])[-K:])], tr))
                # stage1: prior top-K
                want('stage1') and rec('stage1', fresh(pf, enc[np.sort(np.argsort(sc)[-K:])], tr))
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
                idx1 = np.array(sorted(np.argsort(sc)[-mK:].tolist()))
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
                            except Exception as rex:
                                _note_fallback(nm, rex)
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
                                stage12_mode[0] = 'reforward'; print(f"  [stage12] replay failed ({str(rex)[:60]}); reforward", flush=True)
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
                            except Exception as rex:
                                _note_fallback(nm, rex)
                        rec(nm, fresh(pf, enc[np.sort(ridx[sl])], tr))
                    want('randmk_obs') and _selrep_r('randmk_obs', robs)
                    want('randmk_prec') and _selrep_r('randmk_prec', rconf * robs + (1 - rconf) * rprk)
                    if want('s12_efix') or want('s12_evac'):
                        en = pr(energy_score(it['wav'], N)[idx1])
                        want('s12_efix') and _selrep('s12_efix', 0.7 * score + 0.3 * en)
                        want('s12_evac') and _selrep('s12_evac', al * obs + (1 - al) * (0.5 * prk + 0.5 * en))
                    if want('s12_tsmooth'):   # temporal-denoised obs: prior-peak survives if its neighbors are high-obs
                        Wt = a.tsmooth_w   # its own name: W is the SnapKV/H2O window
                        obs_sm = np.array([obs[np.abs(idx1 - idx1[j]) <= Wt].mean() for j in range(mK)])
                        _selrep('s12_tsmooth', al * pr(obs_sm) + (1 - al) * prk)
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
        # --only mode: MERGE new methods into existing file (keep existing full/fastv/stage12/oracle);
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
        out.setdefault('meta', {})['replay_fallbacks'] = dict(replay_fb)
        out.setdefault('peritem', {})[op] = {c: {str(k): v for k, v in d.items()}
                                             for c, d in out_peritem.items()}
        if not out['meta']['split_ok']:
            out['INVALID'] = ('split does not meet the standard: '
                              f"n_fit={out['meta']['n_fit']} (expected "
                              f"{out['meta']['fit_n_expected']}), eval reserve "
                              f"{out['meta']['n_eval']} (needs >= {out['meta']['eval_n_expected']})")
            print('WARNING: ' + out['INVALID'], flush=True)
        json.dump(out, open(fn, 'w'), indent=2); print(f"  [saved partial: {list(out['grid'])}]", flush=True)
    # test is the 2x reserve; the run is complete once _eval_target items are scored.
    if all(len(ckpt.get(o, {}).get('full', {})) >= _eval_target for o in ops):
        try:
            os.remove(ckpt_fn)
        except OSError:
            pass
    print(f"stage12_mode = {stage12_mode[0]}")
    print(f"saved {fn}")


if __name__ == '__main__':
    main()
