"""pairs_x.py <arch> <bench,...> : paired bootstrap (5,000) of ours (stage12) against the continued and
restart baselines on merged MCQ files, per benchmark and op, plus the mean over the benchmarks."""
import json, numpy as np, os, sys
R = os.environ.get("AA_MERGED", "./results/merged")
A = sys.argv[1]; benches = sys.argv[2].split(",")
rng = np.random.default_rng(0); B = 5000
BASE = ("headrouter_cont", "headrouter_uni_cont", "fastv_all_cont", "fastv_cont", "speed", "dart",
        "headrouter", "fastv", "pool", "vad", "random", "s1_cov", "stage1")
def tag(lo, hi):
    return "ours better" if lo > 0 else ("OURS WORSE" if hi < 0 else "tie")
boots = {}
for bench in benches:
    d = json.load(open(f"{R}/mcq_{bench}_{A}.json")); P = d["per_item"]
    for op in ("conservative", "aggressive"):
        if op not in P or "stage12" not in P[op]: continue
        keys = sorted(P[op]["stage12"]); n = len(keys)
        o = np.array([P[op]["stage12"][k] for k in keys], float)
        f = np.array([P[op]["full"][k] for k in keys], float) if "full" in P[op] else None
        idx = rng.integers(0, n, (B, n))
        line = f"{bench:6s} {op[:4]} n={n} full {f.mean() if f is not None else float('nan'):.4f} ours {o.mean():.4f}"
        if f is not None:
            m = (o - f)[idx].mean(1); line += f" (ours-full {o.mean()-f.mean():+.4f} [{np.percentile(m,2.5):+.4f},{np.percentile(m,97.5):+.4f}])"
        print(line)
        for x in BASE:
            if x not in P[op]: continue
            v = np.array([P[op][x][k] for k in keys], float)
            m = (o - v)[idx].mean(1); lo, hi = np.percentile(m, 2.5), np.percentile(m, 97.5)
            boots.setdefault((op, x), {})[bench] = m
            print(f"    - {x:20s} {v.mean():.4f}  diff {o.mean()-v.mean():+.4f} [{lo:+.4f},{hi:+.4f}]  {tag(lo, hi)}")
print("mean over benchmarks (" + ",".join(benches) + ")")
for (op, x), mb in boots.items():
    if len(mb) != len(benches): continue
    m = np.mean([mb[b] for b in benches], 0)
    print(f"  {op[:4]} ours - {x:20s} {np.mean(m):+.4f} [{np.percentile(m,2.5):+.4f},{np.percentile(m,97.5):+.4f}]  {tag(np.percentile(m,2.5), np.percentile(m,97.5))}")
