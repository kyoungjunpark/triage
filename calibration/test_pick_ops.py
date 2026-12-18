#!/usr/bin/env python3
"""Contract test, no GPU: does pick_ops read a calib2-shaped MCQ file and apply the paper's rule?

Five cases, all hand-derivable.

  (1) r1 flat. Divergence falls as r2 rises: .25->.22 .35->.14 .45->.06 .65->.03 .85->.01.
      conservative (.08): .25 and .35 are outside it, .45 is the first inside, and Step 2 takes the
      smallest r1 strictly above .45 -> (r1 .50, r2 .45).
      aggressive (.20): .25 is still outside (.22), .35 is the first inside -> (r1 .50, r2 .35).
      It checks that r2=.25 is not picked at a .20 budget and that r1 stays strictly above r2.

  (2) at r2=.45 the smallest candidate r1=.50 is clearly worse (+.05, well past the .01 tolerance)
      while .65 is not. Step 2 must skip .50 and return .65.

  (3) signal choice. The grid stores both signals: disagreement as
      in (1), probability drop lower (.25->.15 .35->.07 ...). By default pick_ops reads the
      probability drop -> conservative (.50, .35), aggressive (.35, .25); --signal disagree gives
      (1)'s picks. A grid from before the probability drop (sc only, named "agreement") is read as
      it is, and asking it for prob_drop must fail rather than silently use the other signal.

  (4) --check scores given points: on the probability drop (.85,.65) and (.35,.25) both pass
      (.02, .15); on disagreement (.35,.25) reads .22 against .20 and fails, so the exit status is 1.
      A point that is not in the grid fails too.
"""
import json, os, subprocess, sys

R1 = [0.35, 0.50, 0.65, 0.85, 1.0]
R2 = [0.25, 0.35, 0.45, 0.65, 0.85]
DIV = {0.25: 0.22, 0.35: 0.14, 0.45: 0.06, 0.65: 0.03, 0.85: 0.01}
PDROP = {0.25: 0.15, 0.35: 0.07, 0.45: 0.04, 0.65: 0.02, 0.85: 0.01}
HERE = os.path.dirname(os.path.abspath(__file__))


def doc(penalise_small_r1=False, signals=False):
    def split():
        sc, pd, gold = {}, {}, {}
        for r1 in R1:
            for r2 in R2:
                if r2 > r1 + 1e-9:
                    continue
                v = DIV[r2]
                if penalise_small_r1 and r2 == 0.45 and r1 == 0.50:
                    v += 0.05                       # clearly worse than the r1=1.0 reference
                sc[f"{r1},{r2}"] = v
                pd[f"{r1},{r2}"] = PDROP[r2]
                gold[f"{r1},{r2}"] = 0.60 - DIV[r2]  # diagnostic; must steer nothing
        s = {"n": 50, "full": 1.0, "sc": sc, "gold_acc": gold, "gold_full": 0.60}
        if signals:                                  # both signals per split
            s.update({"sc_disagree": dict(sc), "sc_pdrop": pd, "sc": dict(pd)})
        return s
    d = {"bench": "mmsu", "arch": "qwen2_5", "R1_GRID": R1, "R2_GRID": R2,
         "cal": split(), "test": split(),
         "signal": "self-consistency: agreement with the model own full-audio answer"}
    if signals:
        d.update({"signal_name": "prob_drop",
                  "signal": "self-consistency: fall in the probability of the model own full-audio answer"})
    return d


def call(d, path, *args):
    json.dump(d, open(path, "w"))
    r = subprocess.run([sys.executable, "pick_ops.py", path, *args], capture_output=True, text=True, cwd=HERE)
    print(r.stdout.rstrip())
    if r.stderr.strip():
        print("  stderr:", r.stderr.strip())
    return r


def run(d, path, *args):
    r = call(d, path, *args)
    rows = [l.split() for l in r.stdout.strip().split("\n") if l.strip()]
    return {x[1]: (float(x[2]), float(x[3])) for x in rows}


ok = True
PATH = "/tmp/calib_contract.json"
for name, d, args, exp in [
    ("(1) r1 flat", doc(False), (), {"conservative": (0.50, 0.45), "aggressive": (0.50, 0.35)}),
    ("(2) smallest r1 clearly worse", doc(True), (), {"conservative": (0.65, 0.45), "aggressive": (0.50, 0.35)}),
    ("(3a) both signals, default = probability drop", doc(signals=True), (),
     {"conservative": (0.50, 0.35), "aggressive": (0.35, 0.25)}),
    ("(3b) both signals, --signal disagree", doc(signals=True), ("--signal", "disagree"),
     {"conservative": (0.50, 0.45), "aggressive": (0.50, 0.35)}),
    ("(3c) older grid, sc only", doc(False), ("--signal", "disagree"),
     {"conservative": (0.50, 0.45), "aggressive": (0.50, 0.35)}),
]:
    print("== %s ==" % name)
    got = run(d, PATH, *args)
    good = got == exp
    ok &= good
    print("   expected %s\n   got      %s   %s\n" % (exp, got, "PASS" if good else "FAIL"))

print("== (3d) older grid asked for prob_drop ==")
r = call(doc(False), PATH, "--signal", "prob_drop")
good = r.returncode != 0 and not r.stdout.strip()
ok &= good
print("   expected a non-zero exit and no pick; got rc=%d   %s\n" % (r.returncode, "PASS" if good else "FAIL"))

PTS = "conservative:0.85,0.65;aggressive:0.35,0.25"
for name, args, exp_rc, exp in [
    ("(4a) --check on the probability drop", ("--check", PTS), 0, {"conservative": "PASS", "aggressive": "PASS"}),
    ("(4b) --check on disagreement", ("--check", PTS, "--signal", "disagree"), 1,
     {"conservative": "PASS", "aggressive": "FAIL"}),
    ("(4c) --check, point not in the grid", ("--check", "conservative:0.40,0.30"), 1, {"conservative": "FAIL"}),
]:
    print("== %s ==" % name)
    r = call(doc(signals=True), PATH, *args)
    got = {x[1]: x[-1] for x in (l.split() for l in r.stdout.strip().split("\n") if l.strip())}
    good = got == exp and r.returncode == exp_rc
    ok &= good
    print("   expected %s rc=%d\n   got      %s rc=%d   %s\n" % (exp, exp_rc, got, r.returncode, "PASS" if good else "FAIL"))

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
