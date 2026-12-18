"""Generalization test: learned importance eviction on MMAR (mixed sound/speech/music
MC QA). Reuses the MMSU eviction pipeline; only the loader changes. Tests whether learned
importance eviction carries over to NON-speech audio."""
from __future__ import annotations
import os, sys, json, ast, argparse, glob
from dataclasses import dataclass
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from data_mmsu import _resample
from probe_learnability import build, spearman, ridge_fit, ridge_pred, mlp_fit
from importance_evict import clip_enc_g, run_variants, topk_idx

LETTERS = ['A', 'B', 'C', 'D', 'E', 'F']
MMAR_DIR = os.path.join(os.environ.get("AA_DATA_ROOT", "./audio_attn/data"), "benchmarks", "MMAR")


@dataclass
class MRec:
    audio: np.ndarray
    question: str
    choices: list
    answer: str
    modality: str
    def prompt(self):
        opts = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, self.choices))
        return f"{self.question}\n{opts}\nAnswer with the letter of the correct option."
    def answer_letter(self):
        for L, c in zip(LETTERS, self.choices):
            if str(c).strip() == str(self.answer).strip():
                return L
        return ""


def load_mmar(n, mmar_dir=MMAR_DIR):
    import soundfile as sf
    meta = json.load(open(f"{mmar_dir}/MMAR-meta.json"))
    recs = []
    for r in meta:
        if len(recs) >= n:
            break
        try:
            ch = ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else r["choices"]
            if not (2 <= len(ch) <= 6):
                continue
            wav, sr = sf.read(os.path.join(mmar_dir, r["audio_path"]))
            wav = np.asarray(wav, np.float32)
            if wav.ndim > 1:
                wav = wav.mean(1)
            wav = _resample(wav, sr)
            recs.append(MRec(wav, str(r["question"]), [str(x) for x in ch],
                             str(r["answer"]), r.get("modality", "?")))
        except Exception as e:
            continue
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', required=True)
    p.add_argument('--n_train', type=int, default=150)
    p.add_argument('--n_test', type=int, default=150)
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
    cids = torch.tensor([proc.tokenizer.encode(l, add_special_tokens=False)[0] for l in LETTERS],
                        device=a.device)

    recs = load_mmar(a.n_train + a.n_test)
    print(f"MMAR loaded {len(recs)}", flush=True)
    from collections import Counter
    print("modality mix:", dict(Counter(r.modality for r in recs)), flush=True)

    # ---- train predictor ----
    Xtr, ytr = [], []
    for rec in recs[:a.n_train]:
        try:
            enc, g, s, e, _ = clip_enc_g(thinker, build(proc, rec, a.device), audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        Xtr.append(enc.float().cpu().numpy()); ytr.append((g - g.mean()) / (g.std() + 1e-6))
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    w = ridge_fit(Xtr, ytr); net = mlp_fit(Xtr, ytr, a.device)
    def mlp_pred(X):
        with torch.no_grad():
            return net(torch.tensor(X, dtype=torch.float32, device=a.device)).squeeze(-1).cpu().numpy()
    print(f"predictor trained on {len(Xtr)} tokens", flush=True)

    methods = ['mlp', 'linear', 'oracle', 'heuristic', 'random']
    acc = {m: {f: 0 for f in fracs} for m in methods}
    rho = {'mlp': [], 'linear': [], 'heuristic': []}
    acc_full = total = 0; rng = np.random.default_rng(0)
    for rec in recs[a.n_train:]:
        gt = rec.answer_letter()
        if gt not in LETTERS:
            continue
        gi = LETTERS.index(gt)
        try:
            inputs = build(proc, rec, a.device)
            enc, g, s, e, full_last = clip_enc_g(thinker, inputs, audio_tok, a.g_last)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); continue
        N = e - s; encf = enc.float().cpu().numpy()
        sc = {'mlp': mlp_pred(encf), 'linear': ridge_pred(w, encf), 'oracle': g,
              'heuristic': np.linalg.norm(encf, axis=1), 'random': rng.random(N)}
        for k in rho:
            rho[k].append(spearman(sc[k], g))
        acc_full += int(full_last[cids].argmax().item() == gi); total += 1
        variants, key = [], []
        for m in methods:
            for f in fracs:
                kk = max(1, int(N * f))
                variants.append((f"{m}{f}", topk_idx(sc[m], kk))); key.append((m, f))
        last = run_variants(thinker, inputs, enc, s, e, variants, a.device)
        preds = last[:, cids].argmax(-1)
        for (m, f), pr in zip(key, preds):
            acc[m][f] += int(pr.item() == gi)

    print(f"\n==== MMAR (non-speech incl.) accuracy vs keep (n={total}) ====")
    print("predictor rho vs oracle:  " + "  ".join(f"{k}={np.mean(v):+.3f}" for k, v in rho.items()))
    print(f"full audio: {acc_full/max(total,1):.3f}")
    print("method     " + "  ".join(f"{int(f*100):>4d}%" for f in fracs))
    res = {'full': acc_full / max(total, 1), 'n': total, 'fracs': fracs,
           'rho': {k: float(np.mean(v)) for k, v in rho.items()}, 'acc': {}}
    for m in methods:
        row = [acc[m][f] / max(total, 1) for f in fracs]; res['acc'][m] = row
        print(f"{m:10s} " + "  ".join(f"{v:.3f}" for v in row))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=2); print(f"saved {a.out}")


if __name__ == '__main__':
    main()
