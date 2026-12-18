#!/usr/bin/env python3
"""The transcription selector: Steps 1-2 of App. F.1 on a transcription grid.

Reads one asr_calib_wer_*.json grid. `sc` there is WER against the model's own full-audio
hypothesis, averaged over clips, and every cell is scored on the WORSE of the cal and held-out
splits. `gold` sits in the same file and is never read.

Only deployable pairs compete, r2 < r1 < 1: r1 = 1 leaves Stage 1 idle, and r1 = r2 leaves Stage 2
nothing to choose.

  Step 1  r2: the smallest r2 at which some deployable pair holds the tier budget.
  Step 2  r1: at that r2, the smallest r1 whose score is within --slack (.01) of the best
          in-budget r1 there. Every candidate is itself inside the budget, so the budget holds at
          the pair actually shipped.

pick_ops.py, the multiple-choice selector, differs only in where it looks: its Step 1 reads the
full-shortlist row r1 = 1, and its Step 2 compares each r1 with that row. Both rules are stated in
the paper's calibration appendix, and ops_table.py sends each grid to its own selector.

Two fallbacks, each reported on stderr:
  * a tier with no deployable pair inside its budget takes the pair with the smallest drop;
  * a tier that lands on the same pair as the previous, tighter tier takes instead the
    best-scoring pair with a strictly smaller r2, so that two tiers give two operating points.

Output, one line per operating point, in pick_ops.py's format: bench tier r1 r2 ratio sc_worse
"""
from __future__ import annotations
import argparse, json, os, sys

TIERS = [("conservative", 0.08), ("aggressive", 0.20)]   # the paper's two; override with --tiers


def grid(split):
    """{(r1, r2): sc} for one split, NaN cells (no hypothesis produced) left out."""
    out = {}
    for k, v in ((split or {}).get("sc") or {}).items():
        v = v[0] if isinstance(v, (list, tuple)) else v
        if v is not None and v == v:
            r1, r2 = (float(x) for x in k.split(","))
            out[(r1, r2)] = float(v)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("calib_json")
    p.add_argument("--tier", default="")
    p.add_argument("--tiers", default="",
                   help="name:budget pairs, e.g. lossless:0.05,balanced:0.10; default is the paper's two")
    p.add_argument("--label", default="", help="row label for the printed line; defaults to the file's bench")
    p.add_argument("--slack", type=float, default=0.01,
                   help="Step 2 accepts an r1 within this of the best in-budget r1 at the chosen r2")
    p.add_argument("--corpus", action="store_true",
                   help="re-aggregate as corpus WER from the stored hypotheses, as pick_ops.py does; "
                        "the recorded means are used when the hypotheses do not cover every cell")
    a = p.parse_args()
    d = json.load(open(a.calib_json))
    tiers = ([(nm, float(bd)) for nm, bd in (t.split(":") for t in a.tiers.split(","))]
             if a.tiers else TIERS)
    label = a.label or d.get("bench") or d.get("tag") or "?"
    held = "test" if "test" in d else "held"
    cal, test = grid(d.get("cal")), grid(d.get(held))

    if a.corpus:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from pick_ops import corpus_sc
        cc, ct = (grid({"sc": corpus_sc(d.get(s) or {})}) for s in ("cal", held))
        if set(cal) <= set(cc) and set(test) <= set(ct):
            cal, test = cc, ct
        else:
            print("[pick_ops_asr] stored hypotheses do not cover every cell; using the recorded means",
                  file=sys.stderr)

    sc = {k: max(cal[k], test[k]) for k in set(cal) & set(test)}      # worse of the two splits
    dep = sorted(k for k in sc if k[1] < k[0] < 1.0)
    if not dep:
        print(f"[pick_ops_asr] {label}: no deployable pair (r2 < r1 < 1) in the grid", file=sys.stderr)
        return 1

    def pick(budget):
        inb = [k for k in dep if sc[k] <= budget]
        if not inb:
            return min(dep, key=lambda k: (sc[k], k)), False
        r2 = min(k[1] for k in inb)                                   # Step 1
        col = [k for k in inb if k[1] == r2]
        best = min(sc[k] for k in col)
        return min(k for k in col if sc[k] <= best + a.slack), True   # Step 2: smallest such r1

    lines, prev = [], None
    for name, budget in sorted(tiers, key=lambda t: t[1]):            # tightest budget first
        k, ok = pick(budget)
        if not ok:
            print(f"[pick_ops_asr] {label} {name}: no pair within {budget}; "
                  f"taking the smallest drop", file=sys.stderr)
        if k == prev:
            tighter = [c for c in dep if c[1] < prev[1]]
            if tighter:
                k = min(tighter, key=lambda c: (sc[c], c))
                ok = sc[k] <= budget
                print(f"[pick_ops_asr] {label} {name}: same pair as the tier below; taking the "
                      f"best-scoring pair with a smaller r2", file=sys.stderr)
        if not ok:
            print(f"[pick_ops_asr] {label} {name}: {k[0]}/{k[1]} scores {sc[k]:.4f}, "
                  f"over the {budget} budget", file=sys.stderr)
        prev = k
        if not a.tier or name == a.tier:
            lines.append((name, k[0], k[1], sc[k]))

    for name, r1, r2, v in lines:
        print(f"{label} {name} {r1} {r2} {r1/r2:.2f} {v:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
