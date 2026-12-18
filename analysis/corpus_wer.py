#!/usr/bin/env python3
"""Recompute ASR results as corpus WER instead of the mean of per-utterance WER.

The harness averages per-clip WER. That is not how ASR is usually reported, and it is fragile: a
short utterance whose generation runs past the transcript into commentary scores WER well above 1,
and a few such items can move a 300-item mean by more than the gaps between the methods being
compared.

Corpus WER (total edit distance / total reference words) is the standard convention and is robust
to this: the denominator is the whole corpus, so one runaway hypothesis contributes its own errors
and nothing more. Nothing is discarded, so this is a different estimator rather than outlier removal.

Reads the per-clip hypotheses stored in each result file (no re-run, no GPU) and prints corpus WER
next to the stored per-utterance mean for each arm.
"""
from __future__ import annotations
import argparse, glob, json, os, sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in ("baselines", "lib"):            # nz/clean, and what they import in turn
    sys.path.insert(0, os.path.join(_HERE, os.pardir, _d))
from asr_full_matrix import nz, clean


def dist_and_len(ref, hyp, lang=None):
    if lang == 'cmn_hans_cn':
        r = [c for c in nz(ref) if not c.isspace()]
        h = [c for c in nz(clean(hyp)) if not c.isspace()]
    else:
        r, h = nz(ref).split(), nz(clean(hyp)).split()
    if not r:
        return 0, 0
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0] = np.arange(len(r) + 1); d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return int(d[len(r), len(h)]), len(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--arms", default="")
    a = p.parse_args()
    want = set(x for x in a.arms.split(",") if x)

    n_bad = 0
    for pat in a.files:
        for f in sorted(glob.glob(pat)):
            try:
                d = json.load(open(f))
            except Exception as ex:
                n_bad += 1
                print("[skip] %s: unreadable JSON (%s)" % (f, str(ex)[:80]))
                continue
            recs = d.get("hyps") or []
            if not recs:
                continue
            tot = {}
            for rec in recs:
                lang = rec.get("lang")
                for arm, hyp in (rec.get("hyps") or {}).items():
                    if want and arm not in want:
                        continue
                    if hyp is None:
                        continue
                    e, n = dist_and_len(rec["ref"], hyp, lang)
                    t = tot.setdefault(arm, [0, 0, 0])
                    t[0] += e; t[1] += n; t[2] += 1
            old = d.get("wer_stats", {})
            print("=== %s  bench=%s arch=%s r1=%s keeps=%s n=%s"
                  % (os.path.basename(f), d.get("bench"), d.get("arch"), d.get("r1"),
                     d.get("keeps"), d.get("n")))
            print("    %-18s %8s %8s %7s" % ("arm", "corpus", "mean", "n"))
            for arm in sorted(tot, key=lambda k: tot[k][0] / max(tot[k][1], 1)):
                e, n, c = tot[arm]
                om = old.get(arm, {}).get("mean")
                print("    %-18s %8.4f %8s %7d"
                      % (arm, e / max(n, 1), ("%.4f" % om) if om is not None else "-", c))
    if n_bad:
        print("[warn] %d file(s) skipped as unreadable JSON" % n_bad)


if __name__ == "__main__":
    main()
