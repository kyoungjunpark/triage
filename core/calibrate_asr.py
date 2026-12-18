#!/usr/bin/env python3
"""(B) Label-free calibration on transcription -> asr_calib_wer_<tag>.json.

Thin runner for calibration/asr_calib_wer.py, executed unchanged. For every (r1,r2) cell
it free-decodes a transcript from the kept tokens and scores WER against the model's OWN
full-audio hypothesis (the self-consistency divergence) as `sc`; WER against the reference
transcript is stored beside it as `gold` and steers nothing.

    CUDA_VISIBLE_DEVICES=1 python calibrate_asr.py --arch qwen2_5 --bench librispeech \
        --tag ls_3b --n_train 40 --n_cal 50 --n_test 50 --outdir "$RESULTS_DIR"

CUDA-ONLY: the target hardcodes dev='cuda' and has no --device flag, so the launcher refuses to
start unless CUDA_VISIBLE_DEVICES is set (see aa_core.require_device_pin).

The (r1,r2) grid comes from AA_R1_GRID / AA_R2_GRID, not from flags. The 3B path comes from
MODEL_DIR and the 30B path from AA_M30B, not from a flag.
Writes <outdir>/asr_calib_wer_<tag>.json.
"""
import aa_core
aa_core.run("asr_calib_wer.py", cuda_only=True)
