#!/usr/bin/env python3
"""spdtri_check.py asr|ted <test.json> <ref.json> ...   or   spdtri_check.py mcq <merged.json> <shard.json> ...
   or   spdtri_check.py pairs <merged.json>   (a cell merged with its spdtri files as an extra run)

Checks a combination-experiment (speed_tri) output against the complete-set runs on the same clips, windows or
items. Every arm the two share (full, stage12, s12_cont, speed) should agree; then it summarises the speed_tri
shapes. ASR records carry rb_speed_tri[keep] = [N, K, valid tokens, N3, mK3, K3, f]: N3 tokens after the f-times
faster re-encode, Stage 1 keeps mK3 = max(K, r1 N3), Stage 2 keeps K3 = K; MCQ and TEDLIUM records omit the
valid-token count. `pairs` gives speed_tri minus full, ours (stage12 / s12_cont) and speed-up on the merged cell,
with paired bootstrap CIs (5,000 resamples, seed 0; accuracy for MCQ, corpus WER for ASR and TEDLIUM).
CPU only."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from merge_score import nz, ed, _ted_recs, _mcq_records, boot_diff

mode = sys.argv[1]


def shapes(vals):
    v = np.array(vals, dtype=float)
    if v.size == 0:
        return "no rb_speed_tri records"
    if v.shape[1] == 7:   # ASR also records the valid-token count third
        v = np.delete(v, 2, axis=1)
    n_, K, N3, mK3, K3, f = v.T
    return (f"n={len(v)} f median {np.median(f):.3f} (range {f.min():.3f}-{f.max():.3f}); "
            f"N3/N median {np.median(N3 / n_):.3f}; mK3/N3 median {np.median(mK3 / N3):.3f}; "
            f"K3==K {int((K3 == K).sum())}/{len(v)}")


def wer_of(pairs):
    e = w = 0
    for r, h in pairs:
        r, h = nz(r).split(), nz(h or "").split()
        e += ed(r, h); w += len(r)
    return e / max(w, 1)


if mode in ("asr", "ted"):
    test = json.load(open(sys.argv[2]))
    refs = [json.load(open(f)) for f in sys.argv[3:]]
    if mode == "asr":
        uid = lambda r: r["key"]
        T = {uid(r): r for r in test["hyps"]}
        R = {}
        for d in refs:
            for r in d["hyps"]:
                R.setdefault(uid(r), {}).update(r["hyps"])
        hy = lambda r: r["hyps"]
    else:
        uid = lambda r: (r["talk"], r["win"])
        T = {uid(r): r for r in _ted_recs(test)}
        R = {}
        for d in refs:
            for r in _ted_recs(d):
                R.setdefault(uid(r), {}).update(r["hyps"])
        hy = lambda r: r["hyps"]
    shared = [k for k in T if k in R]
    print(f"{len(T)} test units, {len(shared)} in the reference runs")
    arms = sorted({a for k in shared for a in hy(T[k])})
    for a in arms:
        ks = [k for k in shared if a in R[k]]
        if not ks:
            print(f"  {a:16s} test only; WER {wer_of([(T[k]['ref'], hy(T[k])[a]) for k in shared]):.3f}"
                  if mode == "asr" else f"  {a:16s} test only")
            continue
        same = sum(hy(T[k])[a] == R[k][a] for k in ks)
        line = f"  {a:16s} identical {same}/{len(ks)}"
        if mode == "asr":
            line += (f"; WER test {wer_of([(T[k]['ref'], hy(T[k])[a]) for k in ks]):.3f}"
                     f" ref {wer_of([(T[k]['ref'], R[k][a]) for k in ks]):.3f}")
        print(line)
    print("speed_tri:", shapes([v for k in T for v in (T[k].get("rb_speed_tri") or {}).values()]))
elif mode == "mcq":
    M = json.load(open(sys.argv[2]))["per_item"]
    files = sys.argv[3:]
    res, tags = _mcq_records(files, [json.load(open(f)) for f in files])
    for op in res:
        print(f"[{op}] {len(res[op].get('full', {}))} items")
        for arm in sorted(res[op]):
            r = res[op][arm]
            if arm in M.get(op, {}):
                ks = [k for k in r if k in M[op][arm]]
                same = sum(r[k] == M[op][arm][k] for k in ks)
                print(f"  {arm:16s} agree {same}/{len(ks)}; acc test {np.mean([r[k] for k in ks]):.3f}"
                      f" complete set {np.mean([M[op][arm][k] for k in ks]):.3f}")
            else:
                print(f"  {arm:16s} new; acc {np.mean(list(r.values())):.3f}")
                for b in ("full", "stage12", "speed"):
                    ref = res[op].get(b) or M.get(op, {}).get(b, {})
                    ks = [k for k in r if k in ref]
                    if ks:
                        print(f"    vs {b:8s} on {len(ks)}: {np.mean([r[k] for k in ks]):.3f} vs {np.mean([ref[k] for k in ks]):.3f}")
    vals = []
    for f in files:
        for op, g in json.load(open(f)).get("rb_speed_tri", {}).items():
            vals += list(g.values())
    print("speed_tri:", shapes(vals))
elif mode == "pairs":
    d = json.load(open(sys.argv[2]))
    if "per_item" in d:
        rng = np.random.default_rng(0)
        for op, g in d["per_item"].items():
            if "speed_tri" not in g:
                continue
            for b in ("full", "stage12", "speed"):
                ks = [k for k in g["speed_tri"] if k in g.get(b, {})]
                if not ks:
                    continue
                x = np.array([g["speed_tri"][k] - g[b][k] for k in ks])
                bs = x[rng.integers(0, len(x), size=(5000, len(x)))].mean(1)
                print(f"[{op}] speed_tri {np.mean([g['speed_tri'][k] for k in ks]):.3f} - {b:8s}"
                      f" {np.mean([g[b][k] for k in ks]):.3f} = {x.mean():+.3f}"
                      f" [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] (n={len(ks)})")
    else:
        U = d.get("per_clip") or d["per_talk"]
        keys = sorted(U)
        w = np.array([U[k]["w"] for k in keys], dtype=float)
        e = {a: np.array([U[k][a] for k in keys], dtype=float) for a in U[keys[0]] if a != "w"}
        for t in sorted(a for a in e if a.startswith("speed_tri_")):
            k = t[len("speed_tri_"):]
            for b in ("full", f"s12_cont_{k}", f"speed_{k}"):
                if b in e:
                    lo, hi = boot_diff(e, w, t, b, B=5000)
                    print(f"[keep {k}] speed_tri {e[t].sum() / w.sum():.4f} - {b:14s} {e[b].sum() / w.sum():.4f}"
                          f" = {(e[t].sum() - e[b].sum()) / w.sum():+.4f} [{lo:+.4f}, {hi:+.4f}] (n={len(keys)})")
