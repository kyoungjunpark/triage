"""Content-blind audio-token baselines from IBM [2511.20973], applied to frozen models:
uniform average pooling (their best) and uniform sampling (every K-th), plus sel_emb."""
from __future__ import annotations
import os, sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def sel_emb(enc, idx):
    return enc[sorted(idx.tolist() if hasattr(idx, 'tolist') else idx)]


def uniform_sample(enc, k):                       # every ~N/k-th frame (IBM uniform sampling)
    N = enc.shape[0]
    idx = np.linspace(0, N - 1, k).round().astype(int)
    return enc[sorted(set(idx.tolist()))]


def uniform_pool(enc, k):                         # contiguous avg-pool N->k (IBM uniform avg pooling)
    N = enc.shape[0]
    bounds = np.linspace(0, N, k + 1).round().astype(int)
    outs = []
    for i in range(k):
        a, b = bounds[i], max(bounds[i] + 1, bounds[i + 1])
        outs.append(enc[a:b].mean(0))
    return torch.stack(outs)
