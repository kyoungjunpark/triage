#!/usr/bin/env python3
"""Merge the sharded complete-set runs and score them. CPU only, no model.

    merge_score.py asr  --runs 'R/asr_full_matrix_ls3b_*_s*of*.json' --expect 2620 --out ls3b.json
    merge_score.py ted  --runs 'R/asr_longform_tedlium_3b_*rb_cookbook_t*.json[,cont...]' --gold tedlium_gold.json --out ted3b.json
    merge_score.py mcq  --runs 'R/ablnamed_qwen2_5_mmsu_full_s*of*.json' --expect 5000 [--sp 'R/sp_*'] [--cascade C.json] --out mmsu3b.json

Every merge checks completeness against the split (each key exactly once; a missing or duplicated clip
is an error, not a warning) and writes one JSON with per-key outcomes, so any subset (e.g. the clips the
prior never saw) is computed from the same records. WER is corpus WER (total edits over total reference
words) after Whisper's English normaliser; hypotheses are scored as stored, since each run already cleaned
them under its own prompt mode. Intervals are paired percentile bootstraps (clips, or talks on TEDLIUM).
"""
from __future__ import annotations
import argparse, glob, json, os, sys, math, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
sys.path.insert(0, os.path.join(REPO, "lib"))
from whisper.normalizers import EnglishTextNormalizer  # noqa: E402

nz = EnglishTextNormalizer()


def ed(r, h):
    """Word-level Levenshtein (row DP, insertion chains via a running minimum; exact)."""
    n, m = len(r), len(h)
    if n == 0:
        return m
    if m == 0:
        return n
    vocab = {}
    R = np.fromiter((vocab.setdefault(w, len(vocab)) for w in r), np.int64, n)
    H = np.fromiter((vocab.setdefault(w, len(vocab)) for w in h), np.int64, m)
    j = np.arange(m + 1, dtype=np.int64)
    prev = j.copy()
    A = np.empty(m + 1, np.int64)
    for i in range(1, n + 1):
        A[0] = i
        np.minimum(prev[1:] + 1, prev[:-1] + (H != R[i - 1]), out=A[1:])
        prev = j + np.minimum.accumulate(A - j)
    return int(prev[m])


def boot_diff(e, w, a, b, B=10000, seed=0):
    """Paired bootstrap of corpus WER(a) - WER(b) over units; e[arm] and w are per-unit arrays."""
    rng = np.random.default_rng(seed)
    n = len(w)
    idx = rng.integers(0, n, size=(B, n))
    ww = w[idx].sum(1)
    d = (e[a][idx].sum(1) - e[b][idx].sum(1)) / np.maximum(ww, 1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def load_runs(pat):
    files = sorted(glob.glob(pat))
    if not files:
        raise SystemExit(f"no files match {pat}")
    return files, [json.load(open(f)) for f in files]


# ------------------------------------------------------------------------------------------- ASR
def cmd_asr(a):
    # --runs "main[,extra...]": the first pattern is the main run and fixes the clip set; each extra pattern
    # (a continuation pass, AA_RB_SKIP_FULL) only adds arms to those clips. An arm missing on any clip is left
    # out of the merge, loudly.
    pats = a.runs.split(",")
    files, runs = load_runs(pats[0])
    by_key = {}
    for f, d in zip(files, runs):
        if d.get("partial") or not d.get("rb", {}).get("all_clips"):
            raise SystemExit(f"{f}: partial or not an all-clips run")
        for r in d["hyps"]:
            k = r["key"]
            if k in by_key:
                raise SystemExit(f"duplicate clip {k} ({f})")
            by_key[k] = dict(r, hyps=dict(r["hyps"]))
    sizes = {d["rb"]["split_size"] for d in runs}
    assert len(sizes) == 1, sizes
    expect = a.expect or sizes.pop()
    if len(by_key) != expect:
        raise SystemExit(f"{len(by_key)} clips merged, split has {expect}: INCOMPLETE")
    for pat in pats[1:]:
        xf, xr = load_runs(pat)
        seen = set()
        for f, d in zip(xf, xr):
            if d.get("partial") or not d.get("rb", {}).get("all_clips"):
                raise SystemExit(f"{f}: partial or not an all-clips run")
            for r in d["hyps"]:
                k = r["key"]
                if k not in by_key or k in seen:
                    raise SystemExit(f"{f}: clip {k} not in the main run, or duplicated")
                seen.add(k)
                for arm, h in r["hyps"].items():
                    if arm in by_key[k]["hyps"] and by_key[k]["hyps"][arm] != h:
                        raise SystemExit(f"{f}: clip {k} arm {arm} differs from an earlier run")
                    by_key[k]["hyps"][arm] = h
        if len(seen) != len(by_key):     # allowed (e.g. 30B shards 0-6 got a separate continuation pass)
            print(f"  [note] {pat}: covers {len(seen)} of {len(by_key)} clips")
        files += xf
    keys = sorted(by_key)
    arms = sorted(set.intersection(*[set(r["hyps"]) for r in by_key.values()]))
    part = sorted(set.union(*[set(r["hyps"]) for r in by_key.values()]) - set(arms))
    if part:
        print(f"  [WARNING] arms missing on some clips, left out of this merge: {part}")
    e = {arm: np.zeros(len(keys)) for arm in arms}
    w = np.zeros(len(keys))
    for i, k in enumerate(keys):
        r = by_key[k]
        rw = nz(r["ref"]).split()
        w[i] = len(rw)
        for arm in arms:
            e[arm][i] = ed(rw, nz(r["hyps"][arm] or "").split())
    out = {"n": len(keys), "ref_words": int(w.sum()), "files": [os.path.basename(f) for f in files],
           "rb": runs[0]["rb"], "wer": {arm: float(e[arm].sum() / w.sum()) for arm in arms}, "ci_vs": {}}
    # s1_cov_* (Stage 1, bin coverage) first, then s12_cont_* (Triage on transcription)
    ours = [x for x in arms if x.startswith("s1_cov_")] + [x for x in arms if x.startswith("s12_cont_")]
    for o in ours:
        k = o.split("_")[-1]
        for arm in arms:
            if arm.endswith("_" + k) and arm != o:
                out["ci_vs"][f"{o}-{arm}"] = [out["wer"][o] - out["wer"][arm], *boot_diff(e, w, o, arm)]
        out["ci_vs"][f"{o}-full"] = [out["wer"][o] - out["wer"]["full"], *boot_diff(e, w, o, "full")]
    out["per_clip"] = {k: {"w": int(w[i]), **{arm: int(e[arm][i]) for arm in arms}} for i, k in enumerate(keys)}
    json.dump(out, open(a.out, "w"))
    print(f"{a.runs}: n={out['n']} words={out['ref_words']}")
    for arm in sorted(arms, key=lambda x: out["wer"][x]):
        print(f"  {arm:18s} {out['wer'][arm]:.4f}")
    for kk, v in out["ci_vs"].items():
        print(f"  {kk:36s} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]")


# --------------------------------------------------------------------------------------- TEDLIUM
def _ted_recs(d):
    """Per-window records with arms under 'hyps': Qwen writes them that way ('hyps' list), Voxtral as
    'records', and Phi-4 as 'recs' with each arm's hypothesis (a string) flat on the record."""
    if isinstance(d.get("hyps"), list):
        return d["hyps"]
    if "records" in d:
        return d["records"]
    return [{**r, "hyps": {k: v for k, v in r.items() if isinstance(v, str) and k != "ref"}} for r in d["recs"]]


def cmd_ted(a):
    # --runs "main[,extra...]": as for asr, the main pattern fixes the windows and each extra pattern (a
    # continuation pass) only adds arms to them; an arm both runs decode must agree word for word
    pats = a.runs.split(",")
    files, runs = load_runs(pats[0])
    gold = json.load(open(a.gold))
    wins = collections.defaultdict(dict)
    for f, d in zip(files, runs):
        if d.get("partial") or not d.get("rb", {}).get("all_windows"):
            raise SystemExit(f"{f}: partial or not an all-windows run")
        for r in _ted_recs(d):
            if r["win"] in wins[r["talk"]]:
                raise SystemExit(f"duplicate window talk {r['talk']} win {r['win']}")
            wins[r["talk"]][r["win"]] = dict(r, hyps=dict(r["hyps"]))
    for pat in pats[1:]:
        xf, xr = load_runs(pat)
        seen = set()
        for f, d in zip(xf, xr):
            if d.get("partial") or not d.get("rb", {}).get("all_windows"):
                raise SystemExit(f"{f}: partial or not an all-windows run")
            for r in _ted_recs(d):
                t, wi = r["talk"], r["win"]
                if wi not in wins.get(t, {}) or (t, wi) in seen:
                    raise SystemExit(f"{f}: talk {t} win {wi} not in the main run, or duplicated")
                seen.add((t, wi))
                for arm, h in r["hyps"].items():
                    if arm in wins[t][wi]["hyps"] and wins[t][wi]["hyps"][arm] != h:
                        raise SystemExit(f"{f}: talk {t} win {wi} arm {arm} differs from an earlier run")
                    wins[t][wi]["hyps"][arm] = h
        n_main = sum(len(v) for v in wins.values())
        if len(seen) != n_main:
            print(f"  [note] {pat}: covers {len(seen)} of {n_main} windows")
    talks = sorted(wins)
    if a.expect_talks and len(talks) != a.expect_talks:
        raise SystemExit(f"{len(talks)} talks merged, expected {a.expect_talks}: INCOMPLETE")
    for t in talks:
        if sorted(wins[t]) != list(range(len(wins[t]))):
            raise SystemExit(f"talk {t}: windows {sorted(wins[t])} are not contiguous from 0")
    arms = sorted(set.intersection(*[set(r["hyps"]) for t in talks for r in wins[t].values()]))
    e = {arm: np.zeros(len(talks)) for arm in arms}
    w = np.zeros(len(talks))
    for i, t in enumerate(talks):
        ref = nz(gold[str(t)]["text"]).split()
        w[i] = len(ref)
        for arm in arms:
            hyp = " ".join(nz(wins[t][j]["hyps"][arm] or "") for j in sorted(wins[t]))
            e[arm][i] = ed(ref, hyp.split())
    out = {"talks": talks, "windows": sum(len(wins[t]) for t in talks), "ref_words": int(w.sum()),
           "wer": {arm: float(e[arm].sum() / w.sum()) for arm in arms}, "ci_vs": {}, "rb": runs[0]["rb"]}
    for o in [x for x in arms if x.startswith("s1_cov_")] + [x for x in arms if x.startswith("s12_cont_")]:
        k = o.split("_")[-1]
        for arm in arms:
            if (arm.endswith("_" + k) and arm != o) or arm == "full":
                out["ci_vs"][f"{o}-{arm}"] = [out["wer"][o] - out["wer"][arm], *boot_diff(e, w, o, arm)]
    out["per_talk"] = {str(t): {"w": int(w[i]), **{arm: int(e[arm][i]) for arm in arms}} for i, t in enumerate(talks)}
    json.dump(out, open(a.out, "w"))
    print(f"TEDLIUM: {len(talks)} talks, {out['windows']} windows, {out['ref_words']} gold words")
    for arm in sorted(arms, key=lambda x: out["wer"][x]):
        print(f"  {arm:18s} {out['wer'][arm]:.4f}")
    for kk, v in out["ci_vs"].items():
        print(f"  {kk:36s} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]")


# ------------------------------------------------------------------------------------------- MCQ
def _mcq_records(files, runs, key_of_items="rb_items"):
    """{op: {arm: {rb_key: outcome}}}, plus {rb_key: item tags}."""
    res = collections.defaultdict(lambda: collections.defaultdict(dict))
    tags = {}
    for f, d in zip(files, runs):
        items = d["meta"][key_of_items]
        for op, g in d["peritem"].items():
            for arm, per in g.items():
                for ti, v in per.items():
                    k = items[int(ti)]["rb_key"]
                    if k in res[op][arm]:
                        raise SystemExit(f"duplicate {op}/{arm}/{k} ({f})")
                    res[op][arm][k] = float(v)
        for it in items:
            tags[it["rb_key"]] = it
    return res, tags


def mcnemar_one_sided(a, b):
    """Exact one-sided McNemar p for 'a beats b' over paired 0/1 outcomes."""
    n01 = sum(1 for x, y in zip(a, b) if x > y)
    n10 = sum(1 for x, y in zip(a, b) if x < y)
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, i) for i in range(n01, n + 1)) / 2 ** n)


def cmd_mcq(a):
    # --runs "main[,extra...]": extra patterns (continued or conservative-budget passes) add arms; for an arm
    # both runs score (full), the number of identical items is printed and the main run's value is kept.
    pats = a.runs.split(",")
    files, runs = load_runs(pats[0])
    for f, d in zip(files, runs):
        inv = d.get("INVALID")
        if inv and "eval reserve" not in str(inv):
            raise SystemExit(f"{f}: INVALID for another reason: {inv}")
    res, tags = _mcq_records(files, runs)
    for pat in pats[1:]:
        xf, xr = load_runs(pat)
        xres, xtags = _mcq_records(xf, xr)
        if set(xtags) - set(tags):
            raise SystemExit(f"{pat}: items not in the main run")
        for op in xres:
            for arm, per in xres[op].items():
                if arm in res[op]:
                    common = set(per) & set(res[op][arm])
                    agree = sum(per[k] == res[op][arm][k] for k in common)
                    print(f"  [extra check] {op}/{arm}: {agree}/{len(common)} items identical to the main run")
                else:
                    res[op][arm] = per
        files = files + xf
    if a.sp:
        sf, sr = load_runs(a.sp)
        sres, stags = _mcq_records(sf, sr)
        for op in sres:
            if "sp" in sres[op]:
                res[op]["speechprune"] = sres[op]["sp"]
            for c in ("full", "stage1"):   # same items, same model: the number of identical items is printed
                if c in sres[op] and c in res[op]:
                    common = set(sres[op][c]) & set(res[op][c])
                    agree = sum(sres[op][c][k] == res[op][c][k] for k in common)
                    print(f"  [sp check] {op}/{c}: {agree}/{len(common)} items identical to the main run")
    if a.cascade:
        c = json.load(open(a.cascade))
        for op in res:
            res[op]["cascade"] = {r["rb_key"]: r["cascade"] for r in c["recs"]}
    keys = sorted(tags)
    if a.expect and len(keys) != a.expect:
        raise SystemExit(f"{len(keys)} items merged, benchmark has {a.expect}: INCOMPLETE")
    subsets = {"all": keys,
               "unseen": [k for k in keys if not tags[k].get("rb_in_fit") and not tags[k].get("rb_fit_audio")
                          and not tags[k].get("rb_fit_article")]}
    if any(tags[k].get("task") for k in keys):
        for t in sorted({tags[k].get("task") for k in keys if tags[k].get("task")}):
            subsets[f"task:{t}"] = [k for k in keys if tags[k].get("task") == t]
    out = {"n": len(keys), "files": [os.path.basename(f) for f in files], "acc": {}, "mcnemar": {}}
    for op in res:
        for arm, per in res[op].items():
            miss = [k for k in keys if k not in per]
            if miss:
                raise SystemExit(f"{op}/{arm}: {len(miss)} items missing, e.g. {miss[:3]}")
            out["acc"].setdefault(op, {})[arm] = {s: float(np.mean([per[k] for k in ks])) for s, ks in subsets.items()}
        if "stage12" in res[op] and "dart" in res[op]:
            for s in ("all", "unseen"):
                ks = subsets[s]
                out["mcnemar"].setdefault(op, {})[s] = mcnemar_one_sided([res[op]["stage12"][k] for k in ks],
                                                                         [res[op]["dart"][k] for k in ks])
    out["subset_n"] = {s: len(ks) for s, ks in subsets.items()}
    out["per_item"] = {op: {arm: per for arm, per in res[op].items()} for op in res}
    json.dump(out, open(a.out, "w"))
    print(f"{a.runs}: n={len(keys)}  subsets {out['subset_n']}")
    for op in out["acc"]:
        print(f"  [{op}]")
        for arm, v in sorted(out["acc"][op].items(), key=lambda x: -x[1]["all"]):
            print(f"    {arm:12s} all {v['all']:.4f}  unseen {v['unseen']:.4f}")
        if op in out["mcnemar"]:
            print(f"    stage12>dart one-sided McNemar p: {out['mcnemar'][op]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("asr"); s.add_argument("--runs", required=True); s.add_argument("--expect", type=int, default=0)
    s.add_argument("--out", required=True)
    s = sub.add_parser("ted"); s.add_argument("--runs", required=True); s.add_argument("--gold", required=True)
    s.add_argument("--expect_talks", type=int, default=11); s.add_argument("--out", required=True)
    s = sub.add_parser("mcq"); s.add_argument("--runs", required=True); s.add_argument("--expect", type=int, default=0)
    s.add_argument("--sp", default=""); s.add_argument("--cascade", default=""); s.add_argument("--out", required=True)
    a = p.parse_args()
    {"asr": cmd_asr, "ted": cmd_ted, "mcq": cmd_mcq}[a.cmd](a)
