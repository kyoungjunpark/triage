#!/usr/bin/env python3
"""keyproj.py [--qcond_dir D] [--out F] [--benches mmsu,dream,race]: why is the attention an audio token receives
linearly predictable from its encoder output? (Qwen2.5-Omni-3B, multiple choice.)

The language model's first layer reads each audio token through a fixed linear key projection of its RMS-normalised
encoder state, k_j = W_K (g * e_j / rms(e_j)) + b_K. Contracting the keys with the clip's mean audio-row query,
s_j = sum_h qbar_h . k_j / sqrt(d) (pre-RoPE), gives a score that is linear in the normalised state and has no fitted
parameter. On the held-out clips of the qcond extraction (`qcond/extract_qcond.py`: encoder output and the
all-layer attention targets per item) this prints, per benchmark, the mean per-clip Spearman rho (95% bootstrap over
clips, 5,000 resamples, seed 0) against the prior's target (`audio`: all layers, audio rows, Eq. 1) and the question's
target (`text`: all layers, text rows) of:
  - prior     the release prior, ridge_pred(w, e), as deployed;
  - s_lin     the layer-0 key readout above;
  - a0        layer-0 attention received from the audio rows, pre-RoPE, causal within the audio span;
  - rms       the token's RMS norm alone (a shortcut check: does the readout only track loudness or norm?).
Also rho(prior, s_lin) per clip, and the cosine between the prior's weights and the mean readout direction g * u
(u = sum_h W_K^T qbar_h / sqrt(d)). The readout ignores RoPE and the system-prompt rows before the audio, so it is an
intuition for the linear fit, not a model of every layer. GPU (or CPU)."""
import argparse, glob, json, os, sys
import numpy as np
import torch
from torch.torch_version import TorchVersion
torch.serialization.add_safe_globals([TorchVersion])   # extract_qcond.py stores torch.__version__ in each part's meta

REL = os.environ.get('AA_ROOT', '.')
for _d in (os.path.join(REL, 'lib'), os.path.join(REL, 'analysis')):
    if _d not in sys.path:
        sys.path.append(_d)
from model_loader import load_thinker
from probe_learnability import spearman, ridge_pred
import early_cut_validate as ECV

ap = argparse.ArgumentParser()
ap.add_argument('--qcond_dir', default=os.path.join(os.environ.get('RESULTS_DIR', './audio_attn/results'), 'qcond'))
ap.add_argument('--out', default=None)
ap.add_argument('--benches', default='mmsu,dream,race')
ap.add_argument('--prior_npy', default=os.path.join(REL, 'priors', 'qwen2_5_omni_3b.npy'))
ap.add_argument('--model_id', default=os.environ.get('AA_M3B', 'Qwen/Qwen2.5-Omni-3B'))
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
ap.add_argument('--max_parts', type=int, default=0, help='n parts per benchmark only (a smoke test)')
ap.add_argument('--first_part', type=int, default=0, help='with --max_parts: skip this many parts first')
a = ap.parse_args()
out = a.out or os.path.join(a.qcond_dir, 'keyproj.json')
dev = a.device

_, thinker, _ = load_thinker(a.model_id, 'qwen2_5', dev, attn='eager')
_, layers, _, _ = ECV.get_core(thinker)
L0 = layers[0]
att, ln = L0.self_attn, L0.input_layernorm
cfg = thinker.config.text_config if hasattr(thinker.config, 'text_config') else thinker.config
H, HKV = cfg.num_attention_heads, cfg.num_key_value_heads
D = getattr(cfg, 'head_dim', None) or cfg.hidden_size // H
eps = getattr(ln, 'variance_epsilon', getattr(ln, 'eps', 1e-6))
gam = ln.weight.detach().float()
Wq, bq = att.q_proj.weight.detach().float(), att.q_proj.bias.detach().float()
Wk, bk = att.k_proj.weight.detach().float(), att.k_proj.bias.detach().float()
w = np.load(a.prior_npy).astype(np.float32)
print(f'[keyproj] layer 0: H={H} HKV={HKV} d={D} eps={eps}; prior {a.prior_npy} {w.shape}', flush=True)
del thinker, layers, L0, att, ln
torch.cuda.empty_cache() if dev == 'cuda' else None


@torch.no_grad()
def readouts(e):
    """e: [N, 2048] encoder output (the LM's layer-0 input for audio rows) -> s_lin, a0, rms, u."""
    e = e.to(dev).float()
    r = torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + eps)
    x = e * r * gam
    q = (x @ Wq.T + bq).view(-1, H, D)
    k = (x @ Wk.T + bk).view(-1, HKV, D)
    g = H // HKV
    qbar = q.mean(0)                                                     # [H, D]
    s = sum(k[:, h // g] @ qbar[h] for h in range(H)) / D ** .5          # [N]
    u = sum(Wk.view(HKV, D, -1)[h // g].T @ qbar[h] for h in range(H)) / D ** .5   # [2048], s = (x . u) + const
    N = e.shape[0]
    a0 = torch.zeros(N, device=dev)
    mask = torch.ones(N, N, device=dev, dtype=torch.bool).tril()
    for h in range(H):
        lg = (q[:, h] @ k[:, h // g].T) / D ** .5
        lg = lg.masked_fill(~mask, float('-inf'))
        a0 += torch.softmax(lg, -1).sum(0)                               # attention received, summed over rows
    return s.cpu().numpy(), a0.cpu().numpy(), (1 / r.squeeze(-1)).cpu().numpy(), u


def boot(v, B=5000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float('nan')] * 2
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


res = {'model': a.model_id, 'prior_npy': a.prior_npy, 'layer0': {'H': H, 'HKV': HKV, 'd': D}, 'bench': {}}
for b in a.benches.split(','):
    d = os.path.join(a.qcond_dir, b)
    parts = sorted(glob.glob(os.path.join(d, 'part*of*.pt')))
    parts = [p for p in parts if not p.endswith('.feats.pt')]
    parts = parts[a.first_part:a.first_part + a.max_parts] if a.max_parts else parts
    if not parts:
        print(f'[keyproj] {b}: no extraction parts in {d}', flush=True)
        continue
    per = {k: [] for k in ('prior_audio', 'slin_audio', 'a0_audio', 'rms_audio', 'prior_slin',
                           'prior_text', 'slin_text', 'a0_text', 'rms_text')}
    U, seen, n_items = [], set(), 0
    for p in parts:
        x = torch.load(p, map_location='cpu', weights_only=True)
        fe = torch.load(p[:-3] + '.feats.pt', map_location='cpu', weights_only=True)
        byaid = {}
        for it in x['items']:
            if it.get('in_prior_fit') or it.get('rb_fit_audio'):
                continue
            byaid.setdefault(it['aid'], []).append(it)
        for aid, its in byaid.items():
            if aid in seen or aid not in fe:
                continue
            seen.add(aid)
            e = fe[aid]
            s, a0, rms, u = readouts(e)
            U.append(u.cpu().numpy())
            pr = ridge_pred(torch.as_tensor(w), e.float().numpy())
            ga = np.asarray(its[0]['targets']['audio'], float)
            per['prior_audio'].append(spearman(pr, ga)); per['slin_audio'].append(spearman(s, ga))
            per['a0_audio'].append(spearman(a0, ga)); per['rms_audio'].append(spearman(rms, ga))
            per['prior_slin'].append(spearman(pr, s))
            for key, sc in (('prior_text', pr), ('slin_text', s), ('a0_text', a0), ('rms_text', rms)):
                per[key].append(float(np.mean([spearman(sc, np.asarray(it['targets']['text'], float)) for it in its])))
            n_items += len(its)
    ub = np.mean(U, 0) * gam.cpu().numpy()
    cos = float(np.dot(ub, w[:-1]) / (np.linalg.norm(ub) * np.linalg.norm(w[:-1]) + 1e-12))
    r = {'clips': len(seen), 'items': n_items, 'cos_prior_readout': cos}
    for k, v in per.items():
        r[k] = {'mean': float(np.mean(v)), 'ci': boot(v)}
    res['bench'][b] = r
    print(f'[keyproj] {b}: {len(seen)} held-out clips ({n_items} items); cos(prior, layer-0 readout) {cos:+.3f}', flush=True)
    for k in per:
        print(f'    rho {k:12s} {r[k]["mean"]:+.3f} [{r[k]["ci"][0]:+.3f}, {r[k]["ci"][1]:+.3f}]', flush=True)
json.dump(res, open(out, 'w'), indent=1)
print(f'[keyproj] -> {out}', flush=True)
