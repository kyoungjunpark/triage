#!/usr/bin/env python3
"""Set every operating point with the label-free rule of App. F.1.

The calibration runs use the deployed method itself (the released prior, both stages, continued from the cut
layer, the deployed prompts and caps) on the draws listed in calibration/ids/, and this script reads their outputs:

  MCQ  <root>/mcq/ablnamed_<arch>_<bench>_calib_{cal,test}.json   (msweep_ablation_rb.py --only full,stage12)
       drop = fid(full) - fid(stage12): the fall in the probability of the full-audio answer.
  ASR  <root>/asr/asr_full_matrix_calib_<bench>_<arch>_r<r1>.json  (asr_full_matrix_rb.py --only s12_cont, one run
       per r1 over every r2 below it; the r1 = .95 run also decodes full audio)
       drop = WER of s12_cont against the model's own full-audio transcript, averaged over clips.
  TED  <root>/ted/, one file per r1 (asr_longform_rb.py, voxtral_ted_rb.py or phi4_ted_rb.py), on 60 s windows,
       against that run's own full-audio transcript.

Each candidate is judged by the worse of its calibration and held-out drops. Transcription WER uses the scoring
script's own wer(). Each grid is written to <out>/calib_<arch>_<bench>.json in the format pick_ops.py and
pick_ops_asr.py read (so `pick_ops.py --check` can test any point on it), and the points go to
<out>/operating_points.json as {arch: {bench: {budget: [r1, r2, drop, flags]}}}. The two pickers apply Steps 1-2
without the fallback and the two-points clause; a point where they differ is marked in the printout.

Run from experiments/overlay (the wer() imports need it):
  cd experiments/overlay && PYTHONPATH=$PWD:$PYTHONPATH python ../../calibration/label_free_rule.py \
      --root "$RESULTS_DIR/calib" --ids ../../calibration/ids
"""
from __future__ import annotations
import argparse, glob, json, os, re, subprocess, sys

TIERS = [("conservative", 0.08), ("aggressive", 0.20)]
STEP2_TOL = 0.01      # MCQ Step 2: r1 not clearly worse than the full shortlist
ASR_SLACK = 0.01      # transcription Step 2: within .01 of the best in-budget r1 at that r2
ARCHS = ["qwen2_5", "qwen3", "voxtral", "phi4"]
MCQ_BENCH = ["mmsu", "dream", "race"]
ASR_BENCH = ["ls_clean", "fleurs"]
MCQ_R1 = [0.35, 0.5, 0.65, 0.85, 1.0]
MCQ_R2 = [0.1, 0.2, 0.25, 0.35, 0.45, 0.55, 0.65]
ASR_R1 = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]      # transcription: one run per r1,
ASR_R2 = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.5, 0.4, 0.3, 0.2, 0.1]  # over every r2 below it
TED_R1 = [0.95, 0.85, 0.75, 0.65, 0.5, 0.35, 0.2]
TED_R2 = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
HERE = os.path.dirname(os.path.abspath(__file__))


def key(r1, r2):
    return f"{float(r1)},{float(r2)}"


def mean(v):
    return float(sum(v) / len(v)) if v else float("nan")


# --------------------------------------------------------------------------- the rule (App. F.1)
def paper_rule(sc, task):
    """{tier: (r1, r2, drop, flags)} from {(r1, r2): worse-split drop}, as App. F.1 states it."""
    dep = sorted(k for k in sc if k[1] < k[0] < 1.0)          # Stage 1 active, Stage 2 has a choice
    R2 = sorted({k[1] for k in dep})

    def pick_mcq(budget):
        for r2 in R2:                                          # Step 1 on the full-shortlist row
            v0 = sc.get((1.0, r2))
            if v0 is None or v0 > budget:
                continue
            cands = sorted(r1 for (r1, x) in dep if x == r2)
            if not cands:
                continue
            r1 = next((c for c in cands if sc[(c, r2)] <= v0 + STEP2_TOL), None)   # Step 2
            if r1 is None:
                r1 = min(cands, key=lambda c: sc[(c, r2)])
            if sc[(r1, r2)] <= budget:                         # the shipped pair holds the budget
                return (r1, r2), True
        return None, False

    def pick_asr(budget):
        inb = [k for k in dep if sc[k] <= budget]
        if not inb:
            return None, False
        r2 = min(k[1] for k in inb)                            # Step 1
        col = [k for k in inb if k[1] == r2]
        best = min(sc[k] for k in col)
        return min(k for k in col if sc[k] <= best + ASR_SLACK), True   # Step 2

    out, prev = {}, None
    for name, budget in sorted(TIERS, key=lambda t: t[1]):    # tightest budget first
        k, ok = (pick_mcq if task == "mcq" else pick_asr)(budget)
        flags = []
        if not ok:
            k = min(dep, key=lambda c: (sc[c], c))             # no candidate meets it: smallest drop
            flags.append("no-candidate:smallest-drop")
        if k == prev:
            tighter = [c for c in dep if c[1] < prev[1]]
            if tighter:
                k = min(tighter, key=lambda c: (sc[c], c))     # two budgets give two points
                flags.append("distinct-clause")
            else:
                flags.append("SAME-AS-CONSERVATIVE(no smaller r2 in grid)")
        if sc[k] > budget:
            flags.append(f"over-budget({sc[k]:.3f}>{budget})")
        out[name] = (k[0], k[1], sc[k], flags)
        prev = k
    return out


def release_pick(path, task):
    """{tier: (r1, r2, drop)} from the release picker, plus its stderr."""
    exe = os.path.join(HERE, "pick_ops.py" if task == "mcq" else "pick_ops_asr.py")
    exe = os.environ.get("AA_PICK_DIR") and os.path.join(
        os.environ["AA_PICK_DIR"], os.path.basename(exe)) or exe
    r = subprocess.run([sys.executable, exe, path], capture_output=True, text=True)
    res = {}
    for ln in r.stdout.splitlines():
        p = ln.split()
        if len(p) >= 6:
            res[p[1]] = (float(p[2]), float(p[3]), float(p[5]) if p[5] != "nan" else float("nan"))
    return res, r.stderr.strip()


# --------------------------------------------------------------------------- grids
def ids(args, name):
    f = os.path.join(args.ids, name)
    return json.load(open(f)) if os.path.exists(f) else None


def build_mcq(args, arch, bench):
    want = {s: ids(args, f"mcq_{bench}_{s}.json") for s in ("cal", "test")}
    files = {s: f"{args.root}/mcq/ablnamed_{arch}_{bench}_calib_{s}.json" for s in ("cal", "test")}
    if not all(os.path.exists(f) for f in files.values()):
        return None, "missing " + ", ".join(os.path.basename(f) for f in files.values() if not os.path.exists(f))
    g = {"bench": f"{arch}:{bench}", "task": "mcq", "signal_name": "prob_drop",
         "signal": "fall in the probability of the full-audio answer (fid(full) - fid(stage12))",
         "R1_GRID": MCQ_R1, "R2_GRID": MCQ_R2, "src": {}}
    notes = []
    for s, f in files.items():
        d = json.load(open(f))
        ops = d.get("ops", {})
        pd, acc, ns = {}, {}, set()
        for op, cell in d.get("grid", {}).items():
            if "full" not in cell or "stage12" not in cell:
                continue
            r1, r2 = (float(x) for x in ops[op])
            pd[key(r1, r2)] = cell["full"]["fid"] - cell["stage12"]["fid"]
            acc[key(r1, r2)] = cell["stage12"]["acc"]
            ns.add(cell["stage12"]["n"]); ns.add(cell["full"]["n"])
        need = sum(1 for r1 in MCQ_R1 for r2 in MCQ_R2 if r2 < r1)
        if len(pd) < need:
            return None, f"{s}: {len(pd)} of {need} cells"
        got = [x.get("rb_key") for x in d.get("meta", {}).get("rb_items", [])]
        n = max(ns)
        if len(ns) != 1 or (want[s] and n != len(want[s])):
            notes.append(f"{s}: n={sorted(ns)} vs {len(want[s]) if want[s] else '?'} listed")
        if want[s] and got and set(got) != set(want[s]):
            notes.append(f"{s}: scored items differ from the list ({len(set(got) & set(want[s]))} shared)")
        g[s] = {"sc_pdrop": pd, "sc": pd, "gold_acc_never_read": acc, "n": n,
                "full_acc": mean([c["full"]["acc"] for c in d["grid"].values() if "full" in c])}
        g["src"][s] = os.path.basename(f)
    return g, "; ".join(notes)


def _wer_fn(modname, d):
    """The producing script's wer(), with its clean() in the mode that run used: the cookbook
    prompt keeps the whole output (_FIRST_LINE False), and Phi-4 keeps every line of a long-form
    window (LONG on). Hypotheses are stored after clean(); the reference side is not re-cleaned."""
    mod = __import__(modname)
    rb = d.get("rb") or {}
    if hasattr(mod, "_FIRST_LINE"):
        mod._FIRST_LINE = (rb.get("asr_prompt") or "harness") != "cookbook"
    if hasattr(mod, "LONG"):
        mod.LONG["on"] = bool(rb.get("all_windows"))
    return mod.wer


def build_asr(args, arch, bench):
    want = {s: ids(args, f"asr_{bench}_{s}.json") for s in ("cal", "test")}
    files = [(r1, f"{args.root}/asr/asr_full_matrix_calib_{bench}_{arch}_r{r1}.json") for r1 in ASR_R1]
    miss = [os.path.basename(f) for _, f in files if not os.path.exists(f)]
    if miss:
        return None, f"missing {len(miss)} of {len(files)} files, e.g. " + ", ".join(miss[:2])
    D = [(r1, json.load(open(f))) for r1, f in files]
    prompts = {(d.get("rb") or {}).get("asr_prompt") for _, d in D}
    if len(prompts) != 1:
        return None, f"prompts differ across r1 runs: {prompts}"
    wer = _wer_fn("asr_full_matrix_rb", D[0][1])
    for r1, d in D:
        if d.get("INVALID_RAGGED_N") or d.get("partial"):
            return None, f"r{r1}: {d.get('INVALID_RAGGED_N') or 'partial'}"
    full = {r["key"]: r for r in D[0][1]["hyps"] if "full" in r.get("hyps", {})}   # the r1 = .95 run decodes it
    split = {k: s for s in ("cal", "test") for k in (want[s] or [])}
    recs = {s: {} for s in ("cal", "test")}
    notes = []
    for r1, d in D:
        for r in d["hyps"]:
            k = r.get("key")
            if k not in split or k not in full:
                continue
            fr = full[k]
            e = recs[split[k]].setdefault(k, {"ref": fr["ref"], "full_hyp": fr["hyps"]["full"],
                                              "lang": fr.get("lang"), "cells": {}})
            for r2 in ASR_R2:
                h = r["hyps"].get(f"s12_cont_{r2}")
                if r2 < r1 and h is not None:
                    e["cells"][key(r1, r2)] = h
    g = {"bench": f"{arch}:{bench}", "task": "asr", "R1_GRID": ASR_R1, "R2_GRID": ASR_R2,
         "src": [os.path.basename(f) for _, f in files]}
    for s in ("cal", "test"):
        L = list(recs[s].values())
        if want[s] and len(L) != len(want[s]):
            notes.append(f"{s}: {len(L)} of {len(want[s])} listed clips")
        cells = {}
        for e in L:
            for kk, h in e["cells"].items():
                cells.setdefault(kk, []).append(wer(e["full_hyp"], h, e["lang"]))
        ncell = {len(v) for v in cells.values()}
        if len(ncell) > 1:
            notes.append(f"{s}: cells scored on {sorted(ncell)} clips")
        g[s] = {"sc": {kk: mean(v) for kk, v in cells.items()}, "n": len(L), "hyps": L,
                "full_wer_vs_reference": mean([wer(e["ref"], e["full_hyp"], e["lang"]) for e in L])}
    return g, "; ".join(notes)


TED_FILES = {
    "qwen2_5": ("asr_longform_rb", "asr_longform_tedlium_3b*_calib_r{r1}.json", "hyps"),
    "qwen3": ("asr_longform_rb", "asr_longform_tedlium_30b*_calib_r{r1}.json", "hyps"),
    "voxtral": ("voxtral_ted_rb", "voxtral_ted_calib_r{r1}.json", "records"),
    "phi4": ("phi4_ted_rb", "phi4_asr_transfer_ted_calib_r{r1}.json", "recs"),
}


def _arm(rec, arch, name):
    return rec.get(name) if arch == "phi4" else rec.get("hyps", {}).get(name)


def build_ted(args, arch):
    want = {s: [tuple(x) for x in (ids(args, f"ted_{s}.json") or [])] for s in ("cal", "test")}
    mod, pat, lk = TED_FILES[arch]
    files = []                                     # (r1, path), one run per r1
    for r1 in TED_R1:
        pp = pat.format(r1=f"{r1}")
        hit = sorted(glob.glob(f"{args.root}/ted/" + pp))
        if len(hit) != 1:
            return None, f"r{r1}: {len(hit)} files match {pp}"
        files.append((r1, hit[0]))
    D = [(r1, json.load(open(f))) for r1, f in files]
    prompts = {((d.get("rb") or {}).get("asr_prompt"), (d.get("rb") or {}).get("all_windows")) for _, d in D}
    if len(prompts) != 1:
        return None, f"prompt/window settings differ across r1 runs: {prompts}"
    wer = _wer_fn(mod, D[0][1])
    split = {w: s for s in ("cal", "test") for w in want[s]}
    recs = {s: {} for s in ("cal", "test")}
    notes = []
    for fi, (r1, d) in enumerate(D):
        if d.get("partial") or d.get("INVALID_RAGGED_N"):
            return None, f"{os.path.basename(files[fi][1])}: {d.get('INVALID_RAGGED_N') or 'partial'}"
        for r in d[lk]:
            w = (r.get("talk"), r.get("win"))
            if w not in split:
                continue
            fh = _arm(r, arch, "full")
            e = recs[split[w]].setdefault(w, {"ref": r["ref"], "full_hyp": {}, "cells": {}, "lang": None})
            e["full_hyp"][str(fi)] = fh
            for r2 in TED_R2:
                h = _arm(r, arch, f"s12_cont_{r2}")
                if r2 < r1 and h is not None:
                    e["cells"][key(r1, r2)] = (h, str(fi))
    g = {"bench": f"{arch}:ted", "task": "asr", "R1_GRID": TED_R1, "R2_GRID": TED_R2,
         "src": [os.path.basename(f) for _, f in files]}
    for s in ("cal", "test"):
        allw = list(recs[s].values())
        L = [e for e in allw if len(e["full_hyp"]) == len(files)]        # windows every run decoded
        if len(L) != len(want[s]):
            notes.append(f"{s}: {len(L)} of {len(want[s])} listed windows in every r1 run")
        cells, same = {}, 0
        for e in L:
            fh = e["full_hyp"]
            same += len(set(fh.values())) == 1
            for kk, (h, src) in e["cells"].items():
                cells.setdefault(kk, []).append(wer(fh[src], h))     # that run's own full transcript
        if same != len(L):
            notes.append(f"{s}: full transcript differs across the runs on {len(L) - same} windows")
        ncell = {len(v) for v in cells.values()}
        if len(ncell) > 1:
            notes.append(f"{s}: cells scored on {sorted(ncell)} windows")
        g[s] = {"sc": {kk: mean(v) for kk, v in cells.items()}, "n": len(L),
                "hyps": [{"ref": e["ref"], "full_hyp": e["full_hyp"]["0"],
                          "cells": {kk: h for kk, (h, _) in e["cells"].items()}} for e in L]}
    return g, "; ".join(notes)


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="the calibration runs' outputs: <root>/{mcq,asr,ted}/")
    p.add_argument("--ids", required=True, help="the calibration draws (calibration/ids/)")
    p.add_argument("--out", default="", help="default: <root>/grids")
    p.add_argument("--only", default="", help="arch[:bench],... to build")
    a = p.parse_args()
    out = a.out or os.path.join(a.root, "grids")
    os.makedirs(out, exist_ok=True)
    only = [x for x in a.only.split(",") if x]
    picks = {}
    if os.path.exists(os.path.join(out, "operating_points.json")):
        picks = json.load(open(os.path.join(out, "operating_points.json")))
    rows = []
    for arch in ARCHS:
        for bench in MCQ_BENCH + ASR_BENCH + ["ted"]:
            if only and arch not in only and f"{arch}:{bench}" not in only:
                continue
            task = "mcq" if bench in MCQ_BENCH else "asr"
            try:
                g, note = (build_mcq(a, arch, bench) if bench in MCQ_BENCH else
                           build_ted(a, arch) if bench == "ted" else build_asr(a, arch, bench))
            except Exception as ex:                       # one broken case must not hide the others
                g, note = None, f"ERROR {type(ex).__name__}: {ex}"
            if g is None:
                rows.append(f"{arch:8s} {bench:9s} not ready: {note}")
                continue
            path = os.path.join(out, f"calib_{arch}_{bench}.json")
            json.dump(g, open(path, "w"))
            cal, test = g["cal"]["sc"], g["test"]["sc"]
            sc = {tuple(float(x) for x in k.split(",")): max(cal[k], test[k])
                  for k in set(cal) & set(test) if cal[k] == cal[k] and test[k] == test[k]}
            rule = paper_rule(sc, task)
            rel, err = release_pick(path, task)
            picks.setdefault(arch, {})[bench] = {t: [v[0], v[1], round(v[2], 4), v[3]] for t, v in rule.items()}
            for t, (r1, r2, v, fl) in rule.items():
                rr = rel.get(t)
                agree = "" if rr and (rr[0], rr[1]) == (r1, r2) else f"  pick_ops: {rr[0]}/{rr[1]}" if rr else "  pick_ops: none"
                rows.append(f"{arch:8s} {bench:9s} {t[:4]} {r1}/{r2} drop {v:.3f}{agree}"
                            f"{('  ' + ','.join(fl)) if fl else ''}")
            if note:
                rows.append(f"{'':8s} {bench:9s} note: {note}")
            if err:
                rows.append(f"{'':8s} {bench:9s} pick_ops stderr: {err.replace(chr(10), ' | ')[:300]}")
    json.dump(picks, open(os.path.join(out, "operating_points.json"), "w"), indent=1)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
