"""The shared ridge-fitting module (imported, not run; despite the file name it runs no study).

`ridge_fit` / `ridge_pred` are the whole of the prior's training procedure --- one linear solve,
lam=10, no gradient step. The bias is a column of ones appended to X, and the penalty lam*I covers
that column too, so the bias is shrunk along with the weights. `spearman`, `mlp_fit`, `build` and
`SYS` are helpers other scripts import. The `config` and `data_mmsu` imports are kept for their side
effect (config sets a default HF_HOME).
"""
from __future__ import annotations
import os, sys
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


def ridge_fit(X, y, lam=10.0):
    # [w; b] = (Xb^T Xb + lam I)^-1 Xb^T y with Xb = [X, 1]; I includes the bias entry.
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
