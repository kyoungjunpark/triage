#!/usr/bin/env python3
"""(B) No-GPU contract test for the transcription selector. Thin runner for test_pick_ops_asr.py.

Three hand-derivable cases over a synthetic asr_calib_wer-shaped grid. Exits non-zero on failure.
It runs the real pick_ops_asr.py (the target sets its own cwd), so this tests the deployed
selector, not a copy.

    python test_pick_ops_asr.py
"""
import aa_core
aa_core.run("test_pick_ops_asr.py")
