#!/usr/bin/env python3
"""(B) The multiple-choice operating-point selector. Thin runner for pick_ops.py, unchanged.

Reads one calibration grid (calib_<arch>_<bench>.json from calibration/label_free_rule.py, or
asr_calib_wer_*.json); both store `sc`, a divergence against the model's own full-audio output.
The paper's points come from label_free_rule.py, which adds App. F.1's fallback and two-points
clause to these two steps; transcription grids go to pick_ops_asr.py. CPU only.
Prints one line per tier:  <label> <tier> <r1> <r2> <r1/r2> <sc_worse>

    python pick_ops.py "$RESULTS_DIR/calib/grids/calib_qwen2_5_mmsu.json" --check "conservative:0.65,0.25;aggressive:0.35,0.1"
    python pick_ops_asr.py calibration/grids_qwen_asr/qwen2_5_ls_clean.json
"""
import aa_core
aa_core.run("pick_ops.py")
