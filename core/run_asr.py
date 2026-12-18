#!/usr/bin/env python3
"""(C) Run Stage 1 / Stage 2 on transcription. Thin runner for asr_full_matrix.py, unchanged.

Same two stages, scored as free-decode WER at each keep fraction, with the baselines in the same
pass. --r1 is the Stage-1 shortlist ratio and --keeps are the Stage-2 final ratios, so the
operating point chosen by calibrate_asr + pick_ops is passed as --r1 <r1> --keeps <r2>.

    CUDA_VISIBLE_DEVICES=1 python run_asr.py --bench librispeech --arch qwen2_5 --tag ls_3b \
        --n_train 40 --n_test 30 --r1 0.85 --keeps 0.65,0.5,0.35 --cut_L 2 --outdir "$RESULTS_DIR"

CUDA-ONLY: the target hardcodes dev='cuda' and has no --device flag, so the launcher refuses to
start unless CUDA_VISIBLE_DEVICES is set (see aa_core.require_device_pin).

Three arms carry a setup step, each run only when --only asks for that arm (or when --only is
absent, which asks for all of them): vadnn needs a Silero VAD JIT at $AA_WEIGHTS_DIR/silero_vad.jit,
wordonset a wav2vec2 CTC checkpoint at $AA_WEIGHTS_DIR/w2v, and segwise a patch of the audio tower's
eager attention. Without the weights those arms exit with "refusing to fake a VAD" / "refusing to
fake an aligner" rather than substituting something. See the README for how to place them.

Model path comes from AA_M3B / AA_M30B. Writes <outdir>/asr_full_matrix_<tag>.json.
"""
import aa_core
aa_core.run("asr_full_matrix.py", cuda_only=True)
