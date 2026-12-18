"""Encoder-side selection helpers.

splice_emb puts an arbitrary [K, D] set of audio embeddings in place of the N audio
placeholders and returns the last-G logits; select_emb keeps the top-K tokens, and merge_emb
keeps K anchors and blends every other token into its nearest anchor, weighted by importance.
"""
from __future__ import annotations
import os, sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def splice_emb(thinker, inputs_R, sel_emb, s, e, G, device, want_attn=False, g_last=16):
    """Splice arbitrary [K,D] audio embeddings -> forward, last-G logits (+ per-token attn)."""
    ids = inputs_R['input_ids'][0]
    embeds = thinker.get_input_embeddings()(ids)
    seq = torch.cat([embeds[:s], sel_emb.to(embeds.dtype), embeds[e:]], 0).unsqueeze(0)
    am = torch.ones(seq.shape[:2], dtype=torch.long, device=device)
    out = thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                  output_attentions=want_attn, return_dict=True)
    last = out.logits[0, -G:]
    if not want_attn:
        return last, None
    a0, a1 = s, s + sel_emb.shape[0]
    sc = torch.zeros(sel_emb.shape[0], device=device)
    for att in out.attentions:
        sc += att[0, :, -g_last:, a0:a1].sum(dim=(0, 1)).float()
    return last, sc.cpu().numpy()


def select_emb(enc, scores, k):
    idx = sorted(np.argsort(scores)[-k:].tolist())
    return enc[idx], idx


def merge_emb(enc, scores, k):
    """Keep top-k anchors (by position); every other token blends into its nearest anchor,
    weighted by importance. Returns [k, D]."""
    N = enc.shape[0]
    anchors = sorted(np.argsort(scores)[-k:].tolist())
    aarr = np.array(anchors)
    assign = aarr[np.argmin(np.abs(aarr[None, :] - np.arange(N)[:, None]), axis=1)]
    w = np.clip(scores - scores.min() + 1e-3, 1e-3, None)
    out = []
    for a in anchors:
        idx = np.where(assign == a)[0]
        ww = torch.tensor(w[idx] / w[idx].sum(), device=enc.device, dtype=enc.dtype)
        out.append((enc[idx] * ww[:, None]).sum(0))
    return torch.stack(out)


def mean_se(xs):
    a = np.asarray(xs, float)
    return float(a.mean()), float(a.std(ddof=1) / max(np.sqrt(len(a)), 1)) if len(a) > 1 else 0.0
