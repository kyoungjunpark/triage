"""The trained-resampler baseline: a Perceiver connector vs our frozen probe, matched K.

The question it answers: how does a learned resampler (Q-Former/Perceiver) compare at a matched
token budget? Excluding trained reducers as 'a different regime' is defensible, but it is what a
practitioner reaches for first.

This runs it. The comparison is deliberately generous to the
resampler and deliberately identical everywhere else:

  * **Same harness as the frozen-selection comparison on MMSU** -- same MMSU split, same
    `clip_enc_g`/`splice_emb`, same gold-accuracy metric, same keep fractions, so its row sits beside
    `uniform_pool`, `uniform_pool + LoRA ~9M` and our frozen ridge (not recomputed by this script).
  * **Same budget.** The resampler emits exactly k = round(N * frac) tokens, the number our selection
    keeps, per clip. A Q-Former normally emits a *fixed* count regardless of input length, so the
    learned query bank is linearly interpolated to k -- the standard variable-length trick, and the
    only way to put it on our budget rather than its own.
  * **Same supervision -- none.** It is trained by self-distillation against the frozen model's own
    full-audio last-token distribution, the same label-free signal our Stage-1 target uses. No gold
    answers are seen by either side during fitting.
  * **Comparable capacity.** ~8.5M parameters at the default settings, against IBM's ~9M LoRA and
    our 2,049. Printed at startup so the row can state it.
  * **Thinker frozen throughout**, for the resampler as for us. This is the point of the paper's
    regime, and LoRA-on-the-thinker is already the separate `uniform_pool + LoRA` row.

What would make this comparison *unfair to us* and is therefore left in the resampler's favour: it
trains on the evaluation benchmark's own train split, it sees N encoder states and may recombine
them freely (we may only select), and it is ~4,000x our parameter count.

    python perceiver_resampler.py --model_id <path> --n_train 150 --n_test 120 \
        --steps 3000 --out results/perceiver_mmsu.json

Checkpoints every 250 steps to --ckpt so a preempted box resumes instead of restarting.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_mmsu as DM
from probe_learnability import build, ridge_fit, ridge_pred
from importance_evict import clip_enc_g
from ibm_baselines import uniform_pool, sel_emb
from evict_final import splice_emb


def _uniform_pool(enc, k):
    """Contiguous average pool N->k. Local copy so the module has no import cycle with the drivers."""
    N = enc.shape[0]
    b = [round(i * N / k) for i in range(k + 1)]
    return torch.stack([enc[b[i]:max(b[i] + 1, b[i + 1])].mean(0) for i in range(k)])


class PerceiverResampler(nn.Module):
    """N encoder states -> k tokens in the thinker's input space, by cross-attention.

    Bottlenecked at `dz` so the parameter count lands next to the ~9M LoRA baseline rather than at
    the ~50M a full-width version would cost; a resampler far larger than the trained baseline it is
    standing in for would answer a different question.
    """

    def __init__(self, d, dz=512, nq=256, nlayer=2, nhead=8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(nq, dz) * 0.02)
        # See forward(): the module is a *correction* to uniform pooling, and `out` is zero-init so
        # that at step 0 it IS uniform pooling.
        self.inp = nn.Linear(d, dz)
        self.attn = nn.ModuleList(nn.MultiheadAttention(dz, nhead, batch_first=True)
                                  for _ in range(nlayer))
        self.ff = nn.ModuleList(nn.Sequential(nn.Linear(dz, 4 * dz), nn.GELU(), nn.Linear(4 * dz, dz))
                                for _ in range(nlayer))
        self.n1 = nn.ModuleList(nn.LayerNorm(dz) for _ in range(nlayer))
        self.n2 = nn.ModuleList(nn.LayerNorm(dz) for _ in range(nlayer))
        self.nk = nn.LayerNorm(dz)
        self.out = nn.Linear(dz, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, enc, k):
        """k tokens = uniform pooling of `enc` plus a learned correction.

        The first version returned `self.out(q)` outright and it did not work: measured on the
        deployed 3B, its output had norm 67-120 against the encoder states' 32, varying per clip,
        so the frozen thinker read it as noise and answered fluently about nothing (WER > 1.0 at
        every budget after 3000 steps, barely better than at 20). Nothing in the module forced its
        output onto the manifold the thinker reads, and gradients through a frozen 3B are far too
        weak to discover the scale on their own.

        Anchoring on uniform pooling fixes that and is the fairer setup besides: with `out`
        zero-initialised the module *is* uniform pooling at step 0 -- a reducer that demonstrably
        works -- so training can only improve on it, and "you undertrained it" stops being an
        available objection.
        """
        base = _uniform_pool(enc, k)
        q = F.interpolate(self.q.t().unsqueeze(0), size=k, mode="linear",
                          align_corners=True).squeeze(0).t().unsqueeze(0)
        kv = self.nk(self.inp(enc.unsqueeze(0)))
        for a, f, n1, n2 in zip(self.attn, self.ff, self.n1, self.n2):
            h, _ = a(n1(q), kv, kv, need_weights=False)
            q = q + h
            q = q + f(n2(q))
        return base + self.out(q).squeeze(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--n_train", type=int, default=150)
    p.add_argument("--n_test", type=int, default=120)
    p.add_argument("--g_last", type=int, default=4)
    p.add_argument("--fracs", default="0.05,0.1,0.25,0.5")
    p.add_argument("--train_frac", type=float, default=0.25,
                   help="keep fraction the resampler is trained at (the deployed near-lossless one)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dz", type=int, default=512)
    p.add_argument("--nq", type=int, default=256)
    p.add_argument("--nlayer", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    fracs = [float(x) for x in a.fracs.split(",")]

    from transformers import (Qwen2_5OmniProcessor,
                              Qwen2_5OmniThinkerForConditionalGeneration)
    proc = Qwen2_5OmniProcessor.from_pretrained(a.model_id)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        a.model_id, dtype=torch.bfloat16, attn_implementation="eager")
    thinker.requires_grad_(False)
    thinker.to(a.device).eval()
    audio_tok = thinker.config.audio_token_id
    L = ["A", "B", "C", "D"]
    cids = torch.tensor([proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in L],
                        device=a.device)
    ds = DM.load_mmsu(max_samples=a.n_train + a.n_test + 20)

    # ---- precompute the train split once: encoder states, splice span, teacher distribution ------
    # The ridge baseline is fitted on exactly these clips, so both fits see the same data.
    TR, Xtr, ytr = [], [], []
    for i in range(a.n_train):
        rec = DM.row_to_record(ds[i], i)
        try:
            inputs = build(proc, rec, a.device)
            enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        Xtr.append(enc.float().cpu().numpy())
        ytr.append((g - g.mean()) / (g.std() + 1e-6))
        TR.append({"ids": inputs["input_ids"][0].cpu(), "s": s, "e": e,
                   "enc": enc.cpu(), "t": full_last.detach().float().cpu()})
    w = ridge_fit(np.concatenate(Xtr), np.concatenate(ytr))
    print("ridge fit on %d clips / %d tokens" % (len(TR), sum(len(x) for x in Xtr)), flush=True)

    d = TR[0]["enc"].shape[-1]
    R = PerceiverResampler(d, a.dz, a.nq, a.nlayer).to(a.device).to(torch.bfloat16)
    nparam = sum(q.numel() for q in R.parameters())
    print("resampler: d=%d dz=%d nq=%d layers=%d -> %.2fM parameters (ridge: %d)"
          % (d, a.dz, a.nq, a.nlayer, nparam / 1e6, d + 1), flush=True)

    opt = torch.optim.AdamW(R.parameters(), lr=a.lr)
    step0 = 0
    if a.ckpt and os.path.exists(a.ckpt):
        st = torch.load(a.ckpt, map_location=a.device)
        R.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step0 = st["step"]
        print("resumed from %s at step %d" % (a.ckpt, step0), flush=True)

    def student_last(c, k):
        """Last-token logits with the resampler's k tokens spliced in. Differentiable."""
        ids = c["ids"].to(a.device)
        emb = thinker.get_input_embeddings()(ids)
        comp = R(c["enc"].to(a.device).to(torch.bfloat16), k).to(emb.dtype)
        seq = torch.cat([emb[:c["s"]], comp, emb[c["e"]:]], 0).unsqueeze(0)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=a.device)
        return thinker(inputs_embeds=seq, attention_mask=am, use_cache=False,
                       return_dict=True).logits[0, -1]

    # ---- train: self-distil the frozen model's own full-audio distribution -----------------------
    R.train()
    order = list(range(len(TR)))
    step = step0
    rng_t = random.Random(0)
    while step < a.steps:
        rng_t.shuffle(order)
        for i in order:
            c = TR[i]
            N = c["enc"].shape[0]
            k = max(1, int(N * a.train_frac))
            s_log = student_last(c, k)
            t = c["t"].to(a.device)
            loss = F.kl_div(F.log_softmax(s_log.float(), -1), F.softmax(t, -1),
                            reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(R.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                print("  step %d/%d  KL %.4f" % (step, a.steps, loss.item()), flush=True)
            if a.ckpt and step % 250 == 0:
                tmp = a.ckpt + ".tmp"
                torch.save({"model": R.state_dict(), "opt": opt.state_dict(), "step": step}, tmp)
                os.replace(tmp, a.ckpt)
            if step >= a.steps:
                break
    R.eval()

    # ---- eval: MMSU gold accuracy ---------------------------------------------------------------
    methods = ["perceiver", "linear_select", "uniform_pool"]
    acc = {m: {f: 0 for f in fracs} for m in methods}
    acc_full = total = 0
    with torch.no_grad():
        for i in range(a.n_train, a.n_train + a.n_test):
            rec = DM.row_to_record(ds[i], i)
            gt = rec.answer_letter()
            if gt not in L:
                continue
            gi = L.index(gt)
            try:
                inputs = build(proc, rec, a.device)
                enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, a.g_last)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                continue
            N = e - s
            scl = ridge_pred(w, enc.float().cpu().numpy())
            acc_full += int(full_last[cids].argmax().item() == gi)
            total += 1
            for f in fracs:
                k = max(1, int(N * f))
                embs = {
                    "perceiver": R(enc.to(torch.bfloat16), k),
                    "linear_select": sel_emb(enc, np.argsort(scl)[-k:]),
                    "uniform_pool": uniform_pool(enc, k),
                }
                for m, em in embs.items():
                    last, _ = splice_emb(thinker, inputs, em, s, e, 1, a.device)
                    acc[m][f] += int(last[-1][cids].argmax().item() == gi)

    print("\n==== MMSU gold accuracy, trained resampler vs frozen probe (n=%d) ====" % total)
    print("full audio: %.3f" % (acc_full / max(total, 1)))
    print("method          " + "  ".join("%5d%%" % int(f * 100) for f in fracs))
    res = {"full": acc_full / max(total, 1), "n": total, "fracs": fracs,
           "n_train": len(TR), "steps": a.steps, "train_frac": a.train_frac,
           "resampler_params": nparam, "ridge_params": d + 1, "acc": {}}
    for m in methods:
        row = [acc[m][f] / max(total, 1) for f in fracs]
        res["acc"][m] = row
        print("%-15s " % m + "  ".join("%.3f" % v for v in row))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
        print("saved " + a.out)


if __name__ == "__main__":
    main()
