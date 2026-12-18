#!/usr/bin/env python3
"""One table of deployed operating points, both tasks, from the calibration grids.

This walks a results directory, runs each grid's own label-free selector over it -- `pick_ops.py`
for multiple choice, `pick_ops_asr.py` for transcription, the two rules of the paper's calibration
appendix -- and prints the result as one table.

  calib_<arch>_<bench>.json         multiple choice   sc = fall in the probability of its own full-audio
                                                      answer (the default; pick_ops.py takes --signal
                                                      disagree for the alternative)
  asr_calib_wer_<tag>.json          transcription     sc = WER against its own full-audio hypothesis

Usage:
  python ops_table.py [results_dir] [--tiers conservative:0.08,aggressive:0.20] [--corpus] [--tsv]

Each cell reads  r1/r2 (Nx; sc)  where N = 1/r2 is the COMPRESSION FACTOR (audio tokens in
over audio tokens kept). Both selectors print r1/r2, the shortlist multiplier, in their own
fifth column; the two ratios are different numbers and only this one is shown here.

`--corpus` is passed through and only affects transcription, where the stored hypotheses allow
self-consistency to be re-aggregated as a corpus WER instead of a mean over utterances.
"""
from __future__ import annotations
import argparse, glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PICK = os.path.join(HERE, "pick_ops.py")
PICK_ASR = os.path.join(HERE, "pick_ops_asr.py")   # transcription grids


def describe(path):
    """(task, model, bench) from the file's own fields, falling back to its name."""
    try:
        d = json.load(open(path))
    except Exception:
        d = {}
    base = os.path.basename(path)[:-5]
    if base.startswith("asr_calib_wer_"):
        tag = d.get("tag") or base[len("asr_calib_wer_"):]
        arch = d.get("arch") or ("qwen3" if "qwen3" in tag or "30b" in tag else "qwen2_5")
        bench = tag.replace(arch + "_", "").replace("_" + arch, "") or tag
        return "ASR", arch, bench
    arch = d.get("arch") or (base.split("_")[1] if base.count("_") >= 2 else "?")
    return "MCQ", arch, d.get("bench") or base.split("_")[-1]


def select(path, tiers, corpus, task):
    cmd = [sys.executable, PICK_ASR if task == "ASR" else PICK, path]
    if tiers:
        cmd += ["--tiers", tiers]
    if corpus:
        cmd += ["--corpus"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    rows = {}
    for line in r.stdout.strip().split("\n"):
        f = line.split()
        if len(f) == 6:
            # f[4] is the selector's ratio r1/r2 (the shortlist multiplier); this table
            # reports the compression factor 1/r2 instead, so f[4] is not read.
            rows[f[1]] = (float(f[2]), float(f[3]), float(f[5]))
    return rows, [l for l in r.stderr.strip().split("\n") if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", nargs="?", default=os.environ.get("RESULTS_DIR", "results"))
    p.add_argument("--tiers", default="")
    p.add_argument("--corpus", action="store_true")
    p.add_argument("--tsv", action="store_true", help="tab-separated, for pasting into a table")
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.results_dir, "calib_*.json"))) + \
            sorted(glob.glob(os.path.join(a.results_dir, "asr_calib_wer_*.json")))
    if not files:
        sys.exit("no calibration grids under %s" % a.results_dir)

    names = [nm for nm, _ in ((t.split(":")[0], t) for t in a.tiers.split(",")) if nm] \
        if a.tiers else ["conservative", "aggressive"]

    out, notes = [], []
    for f in files:
        task, arch, bench = describe(f)
        rows, err = select(f, a.tiers, a.corpus, task)
        notes += ["  %-28s %s" % (os.path.basename(f), e) for e in err]
        cells = []
        for nm in names:
            if nm in rows:
                r1, r2, sc = rows[nm]
                cells.append("%.2f/%.2f (%.2fx; %.3f)" % (r1, r2, 1.0 / r2, sc))
            else:
                cells.append("--")
        out.append((task, arch, bench, cells))

    sep = "\t" if a.tsv else "  "
    hdr = ["task", "model", "bench"] + names
    w = [max(len(hdr[i]), max((len(r[i]) for r in out), default=0)) for i in range(3)]
    wc = [max(len(names[j]), max((len(r[3][j]) for r in out), default=0)) for j in range(len(names))]
    if not a.tsv:
        print(sep.join([hdr[i].ljust(w[i]) for i in range(3)] +
                       [names[j].ljust(wc[j]) for j in range(len(names))]))
        print(sep.join(["-" * w[i] for i in range(3)] + ["-" * wc[j] for j in range(len(names))]))
    for task, arch, bench, cells in out:
        f3 = [task, arch, bench]
        if a.tsv:
            print(sep.join(f3 + cells))
        else:
            print(sep.join([f3[i].ljust(w[i]) for i in range(3)] +
                           [cells[j].ljust(wc[j]) for j in range(len(names))]))
    print("cell = r1/r2 (Nx; sc);  N = 1/r2 is the compression factor, "
          "sc the self-consistency divergence on the worse split", file=sys.stderr)
    if notes:
        print("\nnotes (a cell reading -- is one where nothing met the budget; on transcription the"
              " selector prints its fallback pair instead and flags it here):", file=sys.stderr)
        print("\n".join(notes), file=sys.stderr)


if __name__ == "__main__":
    main()
