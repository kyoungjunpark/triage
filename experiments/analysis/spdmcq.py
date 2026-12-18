"""spdmcq.py <glob[,glob...]> [...]: per MCQ cell (comma-joined globs of shards: main run, extra passes) and
budget, the speed-up arm's stretch factor and accuracy next to full and ours (stage12), overall and by stretch
bin. Items are matched across files by (shard, item key). Reads only."""
import glob, json, re, sys, numpy as np
BINS = [(1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0), (4.0, 99)]
for pats in sys.argv[1:]:
    fs = sorted(sum((glob.glob(p) for p in pats.split(",")), []))
    P, S = {}, {}
    for f in fs:
        d = json.load(open(f)); sh = re.search(r"_s(\d+)of\d+", f).group(1)
        for op, g in d["peritem"].items():
            for arm in ("full", "stage12", "speed"):
                P.setdefault(op, {}).setdefault(arm, {}).update({f"{sh}:{k}": v for k, v in g.get(arm, {}).items()})
        for op, g in (d.get("rb_speed") or {}).items():
            S.setdefault(op, {}).update({f"{sh}:{k}": v for k, v in g.items()})
    name = re.sub(r"_s\*of\d+\.json|ablnamed_", "", pats.split(",")[0].split("/")[-1])
    if not S: print(f"{name}: no speed arm"); continue
    for op in ("conservative", "aggressive"):
        if op not in S: continue
        ks = [k for k in S[op] if all(k in P[op].get(a, {}) for a in ("full", "stage12", "speed"))]
        if not ks: print(f"{name} {op[:4]}: no items with all three arms"); continue
        f = np.array([S[op][k][4] for k in ks]); acc = {a: np.array([P[op][a][k] for k in ks]) for a in ("full", "stage12", "speed")}
        keep = np.median([S[op][k][3] / S[op][k][0] for k in ks])
        print(f"{name:18s} {op[:4]} n={len(ks):4d} keep {keep:.2f} stretch {np.median(f):.2f} [{np.percentile(f,10):.2f}-{np.percentile(f,90):.2f}]"
              f"  full {acc['full'].mean():.3f} ours {acc['stage12'].mean():.3f} speed {acc['speed'].mean():.3f}  speed-ours {acc['speed'].mean()-acc['stage12'].mean():+.3f}")
        row = []
        for lo, hi in BINS:
            m = (f >= lo) & (f < hi)
            if m.sum() >= 30: row.append(f"x{lo:.1f}-{hi if hi < 99 else 'up'} n{m.sum()} ours {acc['stage12'][m].mean():.3f} speed {acc['speed'][m].mean():.3f}")
        if len(row) > 1: print("      " + " | ".join(row))
