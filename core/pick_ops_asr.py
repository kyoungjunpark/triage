#!/usr/bin/env python3
"""(B) The transcription operating-point selector. Thin runner for pick_ops_asr.py, unchanged.

Reads one asr_calib_wer_*.json grid and applies Steps 1-2 of App. F.1: Step 1 takes the smallest r2 at which some pair r2 < r1 < 1 holds the budget, Step 2 the
smallest r1 there within .01 of the best in-budget one. CPU only. Prints one line per tier, in
pick_ops.py's format:  <label> <tier> <r1> <r2> <r1/r2> <sc_worse>

    python pick_ops_asr.py "$RESULTS_DIR/asr_calib_wer_ls_3b.json"
"""
import aa_core
aa_core.run("pick_ops_asr.py")
