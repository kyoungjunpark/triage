"""DE-RISK probe: is g_thinker (thinker's per-audio-token importance) learnable from
encoder features (+query), given that scalar heuristics gave rho~0.02?

Cheap, NO compressor training. On MMSU (short audio, diverse questions):

  collect per clip:  enc[N,D] (encoder hidden), g[N] (thinker attn received per audio
                     token), q_emb[D] (mean question-token embedding)
  probes (per-clip Spearman + top-K recall on held-out clips):
     - heuristic:      enc L2 norm                       (reproduces ~0.02)
     - linear blind:   Ridge( enc -> g )                 (full features, no query)
     - linear qaware:  Ridge( [enc; q_emb] -> g )        (full features + query)
     - mlp qaware:     small MLP( [enc; q_emb] -> g )
  query-dependence:  same audio, different questions -> how much does g change?
                     (low cross-question agreement => query-conditioning is essential,
                      and explains why query-blind heuristics scored ~0.02)

Verdict logic: if qaware probes >> heuristic, the importance-predictor direction is
alive; if query-dependence is high, novelty #2 (query-aware) is justified.

Run with eager attention (output_attentions). GPU-batched collection.
"""
from __future__ import annotations
import os, sys, argparse
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data_mmsu as DM


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3:
        return 0.0
    ra = a.argsort().argsort() - (len(a) - 1) / 2
    rb = b.argsort().argsort() - (len(b) - 1) / 2
    d = (ra**2).sum()**0.5 * (rb**2).sum()**0.5
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def topk_recall(pred, true, frac=0.25):
    n = len(true); k = max(1, int(n * frac))
    pt = set(np.argsort(pred)[-k:]); tt = set(np.argsort(true)[-k:])
    return len(pt & tt) / k


SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
       "capable of perceiving auditory and visual inputs, as well as generating text and speech.")


def build(proc, rec, device, question_override=None):
    q = question_override if question_override is not None else rec.prompt()
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "audio", "audio": rec.audio},
                                         {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=text, audio=[rec.audio], sampling_rate=16000, return_tensors='pt')
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


@torch.no_grad()
def clip_features(thinker, inputs, audio_tok, g_last='text'):
    """Return (enc[N,D] cpu, g[N] cpu, q_emb[D] cpu) for one clip.

    g_last='text' -> g = attention from text positions after audio (default, no hyperparam)
    g_last=0      -> g = attention from ALL query positions
    g_last=k (int>0) -> g = attention from only the LAST k positions."""
    ids = inputs['input_ids'][0]
    apos = (ids == audio_tok).nonzero(as_tuple=True)[0]
    start, end = int(apos[0]), int(apos[-1]) + 1
    out = thinker(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    g = torch.zeros(end - start, device=ids.device)
    for att in out.attentions:                       # [1,H,Q,Kx]
        if g_last == 'text':
            rows = att[0, :, end:, start:end]        # text positions after audio
        elif g_last <= 0:
            rows = att[0, :, :, start:end]           # all positions
        else:
            rows = att[0, :, -g_last:, start:end]    # last k positions
        g += rows.sum(dim=(0, 1)).float()
    enc = thinker.get_audio_features(inputs['input_features'],
                                     feature_attention_mask=inputs.get('feature_attention_mask'))
    emb = thinker.get_input_embeddings()(ids)        # [T,D]
    q_emb = emb[end:].float().mean(0)                # question/prompt tokens after audio
    return enc.float().cpu().numpy(), g.cpu().numpy(), q_emb.cpu().numpy()


def ridge_fit(X, y, lam=10.0):
    X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y, dtype=torch.float32)
    Xb = torch.cat([X, torch.ones(len(X), 1)], 1)
    A = Xb.T @ Xb + lam * torch.eye(Xb.shape[1])
    w = torch.linalg.solve(A, Xb.T @ y)
    return w


def ridge_pred(w, X):
    X = torch.tensor(X, dtype=torch.float32)
    Xb = torch.cat([X, torch.ones(len(X), 1)], 1)
    return (Xb @ w).numpy()


def mlp_fit(X, y, dev, hidden=512, epochs=300, lr=1e-3):
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.float32, device=dev)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.GELU(),
                        nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.mse_loss(net(Xt).squeeze(-1), yt)
        loss.backward(); opt.step()
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--n_clips', type=int, default=120)
    p.add_argument('--device', default='cuda')
    p.add_argument('--qdep_audios', type=int, default=8, help='# audios for query-dependence')
    p.add_argument('--qdep_questions', type=int, default=6, help='# questions per audio')
    p.add_argument('--out', default=None)
    p.add_argument('--g_last', type=int, default=0,
                   help='0=attn from all positions; k=only last k (answer/decode region)')
    a = p.parse_args()

    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_id)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        a.model_id, dtype=torch.bfloat16, attn_implementation='eager')
    thinker.requires_grad_(False); thinker.to(a.device).eval()
    audio_tok = thinker.config.audio_token_id

    ds = DM.load_mmsu(max_samples=a.n_clips + a.qdep_audios + 20)
    recs = [DM.row_to_record(ds[i], i) for i in range(min(len(ds), a.n_clips))]

    # ---- collect features ----
    per_clip = []
    for i, rec in enumerate(recs):
        try:
            enc, g, q = clip_features(thinker, build(proc, rec, a.device), audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        # z-score g within clip (importance is a per-clip ranking)
        gz = (g - g.mean()) / (g.std() + 1e-6)
        per_clip.append({'enc': enc, 'g': g, 'gz': gz, 'q': q})
        if (i + 1) % 20 == 0:
            print(f"collected {i+1}/{len(recs)}", flush=True)
    print(f"collected {len(per_clip)} clips, mean N={np.mean([len(c['g']) for c in per_clip]):.0f}", flush=True)

    # ---- train/test split by clip ----
    n = len(per_clip); ntr = int(n * 0.7)
    tr, te = per_clip[:ntr], per_clip[ntr:]

    def stack(clips, with_q):
        Xs, ys = [], []
        for c in clips:
            e = c['enc']; N = len(e)
            X = e if not with_q else np.concatenate([e, np.repeat(c['q'][None], N, 0)], 1)
            Xs.append(X); ys.append(c['gz'])
        return np.concatenate(Xs), np.concatenate(ys)

    results = {}

    # heuristic: enc norm
    rh = [spearman(np.linalg.norm(c['enc'], axis=1), c['g']) for c in te]
    kh = [topk_recall(np.linalg.norm(c['enc'], axis=1), c['g']) for c in te]
    results['heuristic_norm'] = (float(np.mean(rh)), float(np.mean(kh)))

    # linear blind / qaware
    for with_q, name in [(False, 'linear_blind'), (True, 'linear_qaware')]:
        Xtr, ytr = stack(tr, with_q); w = ridge_fit(Xtr, ytr)
        rs = [spearman(ridge_pred(w, (c['enc'] if not with_q else
              np.concatenate([c['enc'], np.repeat(c['q'][None], len(c['enc']), 0)], 1))), c['g']) for c in te]
        ks = [topk_recall(ridge_pred(w, (c['enc'] if not with_q else
              np.concatenate([c['enc'], np.repeat(c['q'][None], len(c['enc']), 0)], 1))), c['g']) for c in te]
        results[name] = (float(np.mean(rs)), float(np.mean(ks)))

    # mlp blind (enc only) — the deployed setup
    Xtr, ytr = stack(tr, False); netb = mlp_fit(Xtr, ytr, a.device)
    def mlp_pred_b(X):
        with torch.no_grad():
            return netb(torch.tensor(X, dtype=torch.float32, device=a.device)).squeeze(-1).cpu().numpy()
    rs = [spearman(mlp_pred_b(c['enc']), c['g']) for c in te]
    ks = [topk_recall(mlp_pred_b(c['enc']), c['g']) for c in te]
    results['mlp_blind'] = (float(np.mean(rs)), float(np.mean(ks)))

    # mlp qaware
    Xtr, ytr = stack(tr, True); net = mlp_fit(Xtr, ytr, a.device)
    def mlp_pred(X):
        with torch.no_grad():
            return net(torch.tensor(X, dtype=torch.float32, device=a.device)).squeeze(-1).cpu().numpy()
    rs = [spearman(mlp_pred(np.concatenate([c['enc'], np.repeat(c['q'][None], len(c['enc']), 0)], 1)), c['g']) for c in te]
    ks = [topk_recall(mlp_pred(np.concatenate([c['enc'], np.repeat(c['q'][None], len(c['enc']), 0)], 1)), c['g']) for c in te]
    results['mlp_qaware'] = (float(np.mean(rs)), float(np.mean(ks)))

    # ---- query-dependence: same audio, different questions ----
    qpool = [DM.row_to_record(ds[i], i).prompt() for i in range(a.n_clips, a.n_clips + a.qdep_questions)]
    qdep = []
    for rec in recs[:a.qdep_audios]:
        gmaps = []
        for q in qpool:
            try:
                _, g, _ = clip_features(thinker, build(proc, rec, a.device, question_override=q), audio_tok, a.g_last)
                gmaps.append(g)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        # mean pairwise Spearman across questions (low => query-dependent)
        ps = [spearman(gmaps[i], gmaps[j]) for i in range(len(gmaps)) for j in range(i+1, len(gmaps))]
        if ps:
            qdep.append(float(np.mean(ps)))
    qdep_mean = float(np.mean(qdep)) if qdep else None

    print("\n==== PROBE RESULTS (per-clip Spearman, top-25% recall) ====")
    for k, (r, rec_) in results.items():
        print(f"  {k:16s}  rho={r:+.3f}  recall@25%={rec_:.3f}")
    print(f"\nquery-dependence (same audio, diff question, mean pairwise rho of g): {qdep_mean}")
    print("  (lower => g changes a lot with the question => query-aware needed)")
    h = results['heuristic_norm'][0]; best = max(results['linear_qaware'][0], results['mlp_qaware'][0])
    print(f"\nVERDICT: heuristic rho={h:+.3f}  best learned rho={best:+.3f}")
    print("  ALIVE: learning recovers thinker importance" if best > h + 0.1
          else "  WEAK: learned probe barely beats heuristic -> reconsider direction")

    if a.out:
        import json
        json.dump({'results': results, 'qdep_mean': qdep_mean,
                   'n_clips': len(per_clip)}, open(a.out, 'w'), indent=2)
        print(f"saved {a.out}")


if __name__ == '__main__':
    main()
