#!/usr/bin/env python3
"""Apply the paper's two-step budget selection to a calibration grid, label-free.

Reads either task: asr_calib_wer_*.json, or a calib_<arch>_<bench>.json grid written by label_free_rule.py. Both store `sc`, a divergence
against the model's own full-audio output -- WER against its own hypothesis on transcription; on
multiple choice, the fall in the probability of its own full-audio answer (the paper's signal and
the default), or disagreement with that answer (--signal disagree). Transcription grids go to
pick_ops_asr.py, whose Step 1 reads the pairs r2 < r1 < 1 rather than the r1=1.0 row, and
ops_table.py sends each grid to its own selector.

Every operating point in the paper comes from label_free_rule.py, which applies the two steps below
plus App. F.1's fallback (no candidate within the budget: the smallest drop) and its two-points clause.
This file applies the two steps alone, and --check scores given points against their budgets.

Step 1 fixes r2 on the r1=1.0 row (Stage-1 idle, so that row isolates what the final budget alone
costs): the smallest r2 -- the most compression -- whose self-consistency divergence stays inside
the tier budget. Step 2 fixes r1 among r2 < r1 < 1: the smallest r1, again the most saving, that is
not clearly worse (by more than STEP2_TOL) than the r1=1.0 point at that r2. Both steps read the
same divergence and score every cell on the WORSE of the cal and held-out splits, and the pair
finally chosen must itself be inside the budget. `gold` sits in the same file and is never read here.

If no tier qualifies, the gentlest grid point is printed as a "floor" line and flagged on stderr,
so the output always has at least one line.

This is the multiple-choice selector (pick_ops_asr.py is the transcription one), covered by a
contract test (test_pick_ops.py).

Output, one line per operating point: bench tier r1 r2 ratio sc_worse
With --check, the given points are scored instead of chosen, one line each:
  bench tier r1 r2 ratio sc_worse budget PASS|FAIL      (exit status 1 if any point fails)
"""
from __future__ import annotations
import argparse, json, sys

TIERS = [("conservative", 0.08), ("aggressive", 0.20)]   # the paper's two; override with --tiers
STEP2_TOL = 0.01          # r1 is rejected only if clearly worse than the full shortlist
SIGNAL_KEYS = {"prob_drop": "sc_pdrop", "disagree": "sc_disagree"}   # per-split keys of a multiple-choice grid

try:
    from whisper.normalizers import EnglishTextNormalizer
    _wn = EnglishTextNormalizer()
    norm = lambda s: _wn(s or "")
except Exception:                                  # the same fallback the calibration script uses
    import string
    _tbl = str.maketrans("", "", string.punctuation.replace("'", ""))
    norm = lambda s: " ".join((s or "").lower().translate(_tbl).split())


def _edits(r, h):
    """Levenshtein distance, two rows, pure Python (no numpy needed)."""
    if not r:
        return len(h)
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[len(h)]


REFUSAL = None


def _is_refusal(h):
    """Did the model answer *about* the audio instead of transcribing it?

    Self-consistency scores a compressed hypothesis against the full-audio one. When the full-audio
    pass refuses -- "The audio you provided is a transcription of a passage..." -- a compressed
    hypothesis that transcribes correctly scores near 1.0, so the cell is punished for being right.
    Those clips carry no information about compression and are dropped from both sides.
    """
    global REFUSAL
    if REFUSAL is None:
        import re
        REFUSAL = re.compile(r"^(the |this )?audio (you provided|clip|is|file|recording)|"
                             r"you provided|i'm sorry|i cannot|as an ai|the speaker (is|says)|"
                             r"^(this|the) (passage|text|sentence) ", re.I)
    return bool(REFUSAL.search((h or "").strip()[:120]))


def corpus_sc(split):
    """Self-consistency as corpus WER: total edit distance / total reference words.

    The figures stored in the file are means over utterances, which one runaway hypothesis can
    dominate. Corpus WER drops nothing, it just puts the whole split in the denominator. Hypotheses are saved per clip, so this is a
    re-aggregation and needs no GPU.
    """
    num, den = {}, {}
    for rec in split.get("hyps", []):
        if _is_refusal(rec.get("full_hyp", "")):
            continue
        ref = norm(rec.get("full_hyp", "")).split()
        if not ref:
            continue
        for k, hyp in rec.get("cells", {}).items():
            num[k] = num.get(k, 0) + _edits(ref, norm(hyp).split())
            den[k] = den.get(k, 0) + len(ref)
    return {k: num[k] / den[k] for k in num if den.get(k)}


def stored_signal(d):
    """Which multiple-choice signal a grid's `sc` holds, from its own fields (None on transcription)."""
    if d.get("signal_name") in SIGNAL_KEYS:
        return d["signal_name"]
    s = d.get("signal", "")
    return "prob_drop" if "probability" in s else ("disagree" if "agreement" in s else None)


def read_signal(d, want):
    """(cal, test, name) of the divergence to select on.

    A multiple-choice grid may store both signals per split, sc_pdrop and sc_disagree, with one of
    them copied into sc; a grid with one signal keeps it in sc and names it in `signal`. With no request the probability drop is read when the grid has it, else `sc`.
    """
    cal, test = d["cal"], d["test"]
    if want is None:
        if "sc_pdrop" in cal and "sc_pdrop" in test:
            want = "prob_drop"
        else:
            if stored_signal(d) == "disagree":
                print("[pick_ops] this grid predates the probability-drop signal; selecting on "
                      "answer disagreement", file=sys.stderr)
            return cal["sc"], test["sc"], stored_signal(d) or "sc"
    k = SIGNAL_KEYS[want]
    if k in cal and k in test:
        return cal[k], test[k], want
    if stored_signal(d) == want:
        return cal["sc"], test["sc"], want
    sys.exit(f"[pick_ops] this grid stores no {want} signal (its sc holds {stored_signal(d) or 'an unnamed one'})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("calib_json")
    p.add_argument("--tier", default="")
    p.add_argument("--tiers", default="",
                   help="name:budget pairs, e.g. lossless:0.05,balanced:0.10; default is the paper's two")
    p.add_argument("--label", default="", help="row label for the printed line; defaults to the file's bench")
    p.add_argument("--corpus", action="store_true",
                   help="re-aggregate self-consistency as corpus WER from the stored hypotheses")
    p.add_argument("--signal", choices=sorted(SIGNAL_KEYS), default=None,
                   help="multiple-choice divergence to read when the grid stores both; "
                        "default prob_drop if present, else the grid's sc")
    p.add_argument("--check", default="",
                   help='score given points instead of choosing, e.g. '
                        '"conservative:0.85,0.65;aggressive:0.35,0.25"')
    a = p.parse_args()
    d = json.load(open(a.calib_json))
    R1, R2 = d["R1_GRID"], d["R2_GRID"]
    tiers = ([(nm, float(bd)) for nm, bd in (t.split(":") for t in a.tiers.split(","))]
             if a.tiers else TIERS)
    label = a.label or d.get("bench") or d.get("tag") or "?"
    if a.corpus:
        cal, test = corpus_sc(d["cal"]), corpus_sc(d["test"])
        signal = "corpus WER"
        if not cal or not test:                # no stored hypotheses -> fall back rather than die
            print("[pick_ops] no hypotheses stored; using the recorded means", file=sys.stderr)
            cal, test = d["cal"]["sc"], d["test"]["sc"]
            signal = "sc"
    else:
        cal, test, signal = read_signal(d, a.signal)

    def sc(r1, r2):
        k = f"{r1},{r2}"
        if k not in cal or k not in test:
            return None
        v = [cal[k], test[k]]
        if any(x != x for x in v):             # NaN: the cell never produced a hypothesis
            return None
        return max(v)                          # worse of the two splits

    def step2(r2):
        """Smallest r1 strictly between r2 and 1 that is not clearly worse than the full shortlist."""
        ref = sc(1.0, r2)
        cands = [r1 for r1 in sorted(R1) if r2 + 1e-9 < r1 < 1.0 and sc(r1, r2) is not None]
        if not cands:
            return None
        if ref is not None:
            for r1 in cands:
                if sc(r1, r2) <= ref + STEP2_TOL:
                    return r1
        return min(cands, key=lambda r1: sc(r1, r2))

    if a.check:
        # Score given points against their tier budgets, on the same worse-split value the rule
        # reads. This is how a point chosen some other way is shown to meet the budget.
        budgets = dict(tiers)
        failed = 0
        print(f"[pick_ops] checking on signal: {signal}", file=sys.stderr)
        for item in filter(None, (s.strip() for s in a.check.split(";"))):
            name, pt = (s.strip() for s in item.split(":"))
            if name not in budgets:
                sys.exit(f"[pick_ops] --check: unknown tier {name!r}; tiers are {', '.join(budgets)}")
            r1, r2 = (float(x) for x in pt.split(","))
            v = sc(r1, r2)
            ok = v is not None and v <= budgets[name]
            failed += not ok
            if v is None:
                print(f"[pick_ops] --check: ({r1}, {r2}) is not in this grid", file=sys.stderr)
            print(f"{label} {name} {r1} {r2} {r1/r2:.2f} " + ("not-in-grid" if v is None else f"{v:.4f}")
                  + f" {budgets[name]} {'PASS' if ok else 'FAIL'}")
        sys.exit(1 if failed else 0)

    lines = []
    for name, budget in tiers:
        if a.tier and name != a.tier:
            continue
        # The budget has to hold at the point we actually ship, not just on the r1=1.0 row Step 1
        # reads: Step 2 falls back to the least-bad r1 when nothing clears the tolerance, and that
        # r1 can cost more than the tier allows. So walk r2 from most to least compression and take
        # the first pair whose *final* self-consistency is inside the budget.
        pick = None
        for r2 in sorted(R2):
            v0 = sc(1.0, r2)
            if v0 is None or v0 > budget:
                continue
            r1 = step2(r2)
            if r1 is None:
                print(f"[pick_ops] {name}: r2={r2} has no valid r1 in (r2,1)", file=sys.stderr)
                continue
            if sc(r1, r2) <= budget:
                pick = (r1, r2)
                break
        if pick is None:
            print(f"[pick_ops] no operating point meets the {name} budget ({budget})", file=sys.stderr)
            continue
        lines.append((name, pick[0], pick[1], sc(pick[0], pick[1])))

    if not lines:
        # Nothing qualified: report the gentlest grid point as "floor", which shows how far
        # outside the budget the benchmark sits.
        for r2 in sorted(R2, reverse=True):
            r1 = step2(r2)
            if r1 is not None:
                print("[pick_ops] no tier qualified; measuring the gentlest grid point instead",
                      file=sys.stderr)
                lines.append(("floor", r1, r2, sc(r1, r2)))
                break

    for name, r1, r2, v in lines:
        print(f"{label} {name} {r1} {r2} {r1/r2:.2f} " + ("nan" if v is None else f"{v:.4f}"))


if __name__ == "__main__":
    main()
