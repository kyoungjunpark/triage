"""Paired bootstrap (5,000) of Triage (stage12) and top-K (stage1) against SpeechPrune on merged MCQ files."""
import json, numpy as np, os, sys
R = os.environ.get("AA_MERGED", "./results/merged"); A = sys.argv[1]
for b in sys.argv[2].split(","):
    P = json.load(open(f"{R}/mcq_{b}_{A}.json"))["per_item"]
    for op in ("conservative", "aggressive"):
        keys = sorted(P[op]["stage12"]); n = len(keys); rng = np.random.default_rng(0); idx = rng.integers(0, n, (5000, n))
        v = lambda x: np.array([P[op][x][k] for k in keys], float)
        sp = v("speechprune"); enc = {x: v(x).mean() for x in ("dart", "pool", "vad", "random", "stage1", "s1_cov") if x in P[op]}
        out = f"{b:6s} {op[:4]} n={n} full {v('full').mean():.4f} sp {sp.mean():.4f}"
        for x in ("stage12", "stage1", "s1_cov"):
            if x not in P[op]: continue
            m = (v(x) - sp)[idx].mean(1); out += f" | {x} {v(x).mean():.4f} {v(x).mean()-sp.mean():+.4f} [{np.percentile(m,2.5):+.4f},{np.percentile(m,97.5):+.4f}]"
        print(out); print("        encoder-side:", " ".join(f"{k} {x:.4f}" for k, x in sorted(enc.items(), key=lambda t: -t[1])))
