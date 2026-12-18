#!/usr/bin/env python3
"""(D) Will the prior transfer to this model? The Delta-2 screen, run before fitting anything.

    Delta_2 = || h_2 - h_0 || / || h_0 ||

averaged over the audio positions and over clips: how far the language model's first two layers
move the encoder's output. The prior transfers to models whose language model works on the audio
positions in its first layers (large Delta_2), and it fails where they barely move (small Delta_2), as
on the two Qwen-Audio models. Layer 2 is not tuned -- it is where Stage 2 already cuts, and it is also
where the two classes sit furthest apart.

Splice 20 unlabelled clips into the model's own deployment prompt, run ONE forward pass, read the
number. No ridge, no labels, no downstream run; about two minutes end to end on one A100 including
model loading. Compare against a threshold of 0.25:

    Delta_2 >= 0.25   the prior is expected to transfer -- go and fit it
    Delta_2 <  0.25   expect the read to collapse -- fitting is probably not worth the GPU time

A threshold of 0.25 splits the thirteen models of the paper. It is a classifier, not a law.

This file is a THIN RUNNER for analysis/integration_probefree.py, which is executed unchanged.
That script measures four probe-free quantities and writes them all; `drift_L2` is Delta_2. This
file adds only the threshold and the verdict; it does not recompute anything.

    python core/screen_transfer.py --arch qwen2_5 --model Qwen/Qwen2.5-Omni-3B
    python core/screen_transfer.py --arch qwen2audio --model Qwen/Qwen2-Audio-7B-Instruct

Note `--n` defaults to 20 here, the screen's own sample size; the underlying script defaults to 24.
Pass --offset to take a disjoint block of clips.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import aa_core

THRESHOLD = 0.25          # see the docstring
TARGET = "integration_probefree.py"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arch", required=True, help="loader arch, e.g. qwen2_5 / qwen3 / voxtral / phi4")
    p.add_argument("--model", required=True, help="HuggingFace id or local snapshot path")
    p.add_argument("--n", type=int, default=20, help="clips (the screen uses 20)")
    p.add_argument("--clips", default="librispeech", choices=("librispeech", "fleurs", "tedlium"))
    p.add_argument("--offset", type=int, default=0, help="take a disjoint block of clips")
    p.add_argument("--out", default="", help="JSON path; defaults under $RESULTS_DIR")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    a = p.parse_args()

    out = a.out or os.path.join(os.environ.get("RESULTS_DIR", "."),
                                "screen_%s.json" % a.arch)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    argv = ["--arch", a.arch, "--model", a.model, "--n", str(a.n),
            "--clips", a.clips, "--offset", str(a.offset),
            "--out", out]
    try:
        aa_core.run(TARGET, argv)
    except SystemExit as e:                      # the target ends with sys.exit(main())
        if e.code not in (0, None):
            raise

    res = json.load(open(out))
    d2 = res.get("drift_L2")
    per = [x for x in res.get("drift_L2_perclip", []) if x == x]
    if d2 is None:
        sys.exit("[screen] %s has no drift_L2; the forward pass produced nothing" % out)

    print()
    print("=" * 66)
    print("  Delta_2 = %.4f      (%s, n=%d clips%s)"
          % (d2, a.clips, res.get("n_clips", a.n),
             "" if not a.offset else ", offset %d" % a.offset))
    if per:
        print("  per-clip range [%.4f, %.4f]" % (min(per), max(per)))
    ok = d2 >= a.threshold
    print("  threshold %.2f  ->  %s" % (a.threshold, "PASS" if ok else "FAIL"))
    print()
    if ok:
        print("  The language model moves the audio positions substantially in its first two layers.")
        print("  Expect the Stage-1 prior to transfer. Fit it with analysis/cross_type_universal.py.")
    else:
        print("  The language model barely moves the audio positions in its first two layers, so the")
        print("  prior is expected to fail. Fitting is probably not worth the GPU time.")
    print("=" * 66)
    print("full measurement (four probe-free quantities): %s" % out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
