#!/usr/bin/env python3
"""Contract test, no GPU: does pick_ops_asr apply the paper's transcription rule?

One synthetic asr_calib_wer-shaped grid, r1 in {.80 .85 .90 .95 1.0}, r2 in {.50 .70 .80 .90}.
Cells with r1 = 1 or r1 = r2 are given attractive scores on purpose; neither may ever be picked.

  (1) Step 1 reads the deployable pairs, not the r1 = 1 row. conservative (.08): the r1 = 1 row is
      over budget at r2 = .70 (.12), but (.90,.70) .075 and (.85,.70) .079 are inside, so r2 = .70;
      both are within .01 of the best, and Step 2 takes the smaller r1 -> (.85, .70). pick_ops.py
      would stop at r2 = .80 here, which is why transcription has its own selector.
      aggressive (.20): r2 = .50, best (.85,.50) .17; (.80,.50) .185 is more than .01 worse, so
      Step 2 skips the smaller r1 -> (.85, .50).

  (2) the fallbacks. Nothing is inside .08, so conservative takes the smallest drop among
      deployable pairs, (.95,.90) .155 -- not (1.0,.90) .12. aggressive would land on the same pair,
      so it takes the best-scoring pair with a smaller r2, (.95,.70) .204 -- not the tightest r2,
      and not (.95,.80) .21.

  (3) the worse of the two splits. As (1), but (.85,.70) scores .09 on the held-out split alone:
      it leaves the conservative budget, and conservative moves to (.90, .70).
"""
import json, os, subprocess, sys

R1 = [0.80, 0.85, 0.90, 0.95, 1.0]
R2 = [0.50, 0.70, 0.80, 0.90]

CASE1 = {(0.90, 0.90): .01, (0.95, 0.90): .04, (1.0, 0.90): .03,
         (0.80, 0.80): .02, (0.85, 0.80): .07, (0.90, 0.80): .055, (0.95, 0.80): .05, (1.0, 0.80): .05,
         (0.80, 0.70): .095, (0.85, 0.70): .079, (0.90, 0.70): .075, (0.95, 0.70): .10, (1.0, 0.70): .12,
         (0.80, 0.50): .185, (0.85, 0.50): .17, (0.90, 0.50): .19, (0.95, 0.50): .25, (1.0, 0.50): .30}
CASE2 = {(0.90, 0.90): .05, (0.95, 0.90): .155, (1.0, 0.90): .12,
         (0.80, 0.80): .10, (0.85, 0.80): .25, (0.90, 0.80): .23, (0.95, 0.80): .21, (1.0, 0.80): .16,
         (0.80, 0.70): .31, (0.85, 0.70): .29, (0.90, 0.70): .26, (0.95, 0.70): .204, (1.0, 0.70): .24,
         (0.80, 0.50): .50, (0.85, 0.50): .47, (0.90, 0.50): .44, (0.95, 0.50): .41, (1.0, 0.50): .45}


def doc(cells, held_override=None):
    def split(over):
        sc = {f"{r1},{r2}": v for (r1, r2), v in cells.items()}
        sc.update({f"{r1},{r2}": v for (r1, r2), v in (over or {}).items()})
        gold = {k: 0.40 - v for k, v in sc.items()}          # diagnostic; must steer nothing
        return {"n": 50, "full_wer": 0.11, "hyps": [], "sc": sc, "gold": gold}
    return {"bench": "librispeech", "arch": "qwen2_5", "R1_GRID": R1, "R2_GRID": R2,
            "cal": split(None), "test": split(held_override)}


def run(d, path):
    json.dump(d, open(path, "w"))
    r = subprocess.run([sys.executable, "pick_ops_asr.py", path], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    print(r.stdout.rstrip())
    if r.stderr.strip():
        print("  stderr:", r.stderr.strip().replace("\n", "\n          "))
    rows = [l.split() for l in r.stdout.strip().split("\n") if l.strip()]
    return {x[1]: (float(x[2]), float(x[3])) for x in rows if len(x) == 6}


ok = True
for name, d, exp in [
    ("(1) Step 1 on the pairs, Step 2 within .01", doc(CASE1),
     {"conservative": (0.85, 0.70), "aggressive": (0.85, 0.50)}),
    ("(2) smallest drop, then a strictly smaller r2", doc(CASE2),
     {"conservative": (0.95, 0.90), "aggressive": (0.95, 0.70)}),
    ("(3) worse of the two splits", doc(CASE1, {(0.85, 0.70): .09}),
     {"conservative": (0.90, 0.70), "aggressive": (0.85, 0.50)}),
]:
    print("== %s ==" % name)
    got = run(d, "/tmp/asr_calib_contract.json")
    good = got == exp
    ok &= good
    print("   expected %s\n   got      %s   %s\n" % (exp, got, "PASS" if good else "FAIL"))

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
