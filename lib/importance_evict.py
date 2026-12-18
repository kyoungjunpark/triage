"""Learned importance-guided audio-token eviction.

Thinker importance is decodable from encoder hidden states (see probe_learnability),
so:

  train a tiny predictor  s_hat = f(encoder_hidden[i])  to match thinker importance g[i]
  at inference: keep the top-K audio tokens by s_hat, splice ONLY those into the
  frozen thinker (drop the rest BEFORE the thinker), measure MMSU accuracy vs K.

Baselines per K: oracle (true g, upper bound), heuristic (enc norm = IBM-style),
random.

Frozen encoder + frozen thinker. All (K x method) variants for a clip run as ONE
batched thinker forward (GPU-efficient).
"""
from __future__ import annotations
import os, sys, json, argparse
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_mmsu as DM
from probe_learnability import build, spearman, ridge_fit, ridge_pred, mlp_fit, SYS  # reuse


@torch.no_grad()
def clip_enc_g(thinker, inputs, audio_tok, g_last='text'):
    """Full forward: return enc[N,D], g[N] (oracle importance), span, full last-logits.

    g_last='text' -> attention from text positions after audio
    g_last='audio' -> audio->audio attention (query-agnostic; the deployed Stage-1 target)
    g_last=k (int>0) -> attention from last k positions
    g_last=0  -> attention from all positions."""
    ids = inputs['input_ids'][0]
    apos = (ids == audio_tok).nonzero(as_tuple=True)[0]
    start, end = int(apos[0]), int(apos[-1]) + 1
    out = thinker(**inputs, output_attentions=True, use_cache=False, return_dict=True)
    g = torch.zeros(end - start, device=ids.device)
    for att in out.attentions:
        if g_last == 'text':
            rows = att[0, :, end:, start:end]
        elif g_last == 'audio':
            rows = att[0, :, start:end, start:end]
        elif g_last > 0:
            rows = att[0, :, -g_last:, start:end]
        else:
            rows = att[0, :, :, start:end]
        g += rows.sum(dim=(0, 1)).float()
    enc = thinker.get_audio_features(inputs['input_features'],
                                     feature_attention_mask=inputs.get('feature_attention_mask'))
    return enc, g.cpu().numpy(), start, end, out.logits[0, -1]


@torch.no_grad()
def run_variants(thinker, inputs, enc, start, end, variants, device):
    """variants: list of (name, keep_idx ndarray). Build [prefix, enc[keep], trailing] for
    each, left-pad into one batch, return last-position logits [V, vocab]."""
    ids = inputs['input_ids'][0]
    embeds = thinker.get_input_embeddings()(ids)        # [T,D]
    prefix, trailing = embeds[:start], embeds[end:]
    seqs = []
    for _, keep in variants:
        sel = enc[sorted(keep.tolist())]                # preserve temporal order
        seqs.append(torch.cat([prefix, sel.to(embeds.dtype), trailing], 0))
    S = max(s.shape[0] for s in seqs); V = len(seqs); D = embeds.shape[-1]
    batch = embeds.new_zeros(V, S, D); attn = torch.zeros(V, S, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        batch[i, S - s.shape[0]:] = s; attn[i, S - s.shape[0]:] = 1
    return thinker(inputs_embeds=batch, attention_mask=attn, use_cache=False,
                   return_dict=True).logits[:, -1]      # [V, vocab]


def topk_idx(score, k):
    return np.argsort(score)[-k:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--n_train', type=int, default=150)
    p.add_argument('--n_test', type=int, default=120)
    p.add_argument('--g_last', type=int, default=4)
    p.add_argument('--fracs', default='0.05,0.1,0.25,0.5')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    fracs = [float(x) for x in a.fracs.split(',')]

    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_id)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        a.model_id, dtype=torch.bfloat16, attn_implementation='eager')
    thinker.requires_grad_(False); thinker.to(a.device).eval()
    audio_tok = thinker.config.audio_token_id
    letters = ['A', 'B', 'C', 'D']
    cids = torch.tensor([proc.tokenizer.encode(l, add_special_tokens=False)[0] for l in letters],
                        device=a.device)

    ds = DM.load_mmsu(max_samples=a.n_train + a.n_test + 20)

    # ---- collect training labels (enc -> g) ----
    print("collecting training labels...", flush=True)
    Xtr, ytr = [], []
    for i in range(a.n_train):
        rec = DM.row_to_record(ds[i], i)
        try:
            enc, g, s, e, _ = clip_enc_g(thinker, build(proc, rec, a.device), audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        gz = (g - g.mean()) / (g.std() + 1e-6)
        Xtr.append(enc.float().cpu().numpy()); ytr.append(gz)
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    print(f"train tokens={len(ytr)}", flush=True)
    w = ridge_fit(Xtr, ytr)
    net = mlp_fit(Xtr, ytr, a.device)
    def mlp_pred(X):
        with torch.no_grad():
            return net(torch.tensor(X, dtype=torch.float32, device=a.device)).squeeze(-1).cpu().numpy()

    # ---- eval: accuracy vs K per method ----
    methods = ['mlp', 'linear', 'oracle', 'heuristic', 'random']
    acc = {m: {f: 0 for f in fracs} for m in methods}
    acc_full = 0; total = 0
    rng = np.random.default_rng(0)
    print("evaluating...", flush=True)
    for i in range(a.n_train, a.n_train + a.n_test):
        rec = DM.row_to_record(ds[i], i); gt = rec.answer_letter()
        if gt not in letters:
            continue
        gi = letters.index(gt)
        try:
            inputs = build(proc, rec, a.device)
            enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        N = e - s
        encf = enc.float().cpu().numpy()
        scores = {'mlp': mlp_pred(encf), 'linear': ridge_pred(w, encf), 'oracle': g,
                  'heuristic': np.linalg.norm(encf, axis=1), 'random': rng.random(N)}
        # full baseline
        acc_full += int(full_last[cids].argmax().item() == gi); total += 1
        # build all (method,frac) variants -> one batched forward
        variants, key = [], []
        for m in methods:
            for f in fracs:
                k = max(1, int(N * f))
                variants.append((f"{m}_{f}", topk_idx(scores[m], k))); key.append((m, f))
        last = run_variants(thinker, inputs, enc, s, e, variants, a.device)  # [V,vocab]
        preds = last[:, cids].argmax(-1)
        for (m, f), pr in zip(key, preds):
            acc[m][f] += int(pr.item() == gi)

    print(f"\n==== MMSU accuracy vs keep-fraction (n={total}) ====")
    print(f"full audio: {acc_full/max(total,1):.3f}")
    hdr = "method     " + "  ".join(f"{int(f*100):>4d}%" for f in fracs)
    print(hdr)
    res = {'full': acc_full / max(total, 1), 'n': total, 'fracs': fracs, 'acc': {}}
    for m in methods:
        row = [acc[m][f] / max(total, 1) for f in fracs]
        res['acc'][m] = row
        print(f"{m:10s} " + "  ".join(f"{v:.3f}" for v in row))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=2); print(f"saved {a.out}")


if __name__ == '__main__':
    main()
