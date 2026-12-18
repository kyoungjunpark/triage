# Environment for the core entry points. Source it from the repository root:  . core/env.sh
#
# Everything defaults to a path under the repository root, and every variable can be overridden
# by exporting it beforehand. If your data, model cache or conda environment live somewhere else,
# put those exports in a site file (see AA_SITE_ENV below).

_core_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
AA_ROOT="${AA_ROOT:-$(dirname "$_core_dir")}"
export AA_ROOT

# Optional site file, sourced first so anything it exports wins over the defaults below. It
# defaults to core_site_env.sh in the parent of the repository root; override with AA_SITE_ENV.
_site="${AA_SITE_ENV:-$AA_ROOT/../core_site_env.sh}"
[ -f "$_site" ] && . "$_site"

# Where the runners look for a target script: a colon-separated list, searched in order.
# The default is this repository's own directories, so nothing outside the repository is needed.
export AA_CODE="${AA_CODE:-$AA_ROOT/lib:$AA_ROOT/calibration:$AA_ROOT/baselines:$AA_ROOT/analysis}"
# The same list as PYTHONPATH, for running the release scripts directly rather than through core/.
export PYTHONPATH="${AA_CODE}${PYTHONPATH:+:$PYTHONPATH}"

# Interpreter used by verify.sh; whatever `python` resolves to unless you override it.
export AA_PYTHON="${AA_PYTHON:-python}"

# Data. AA_DATA_ROOT is the MCQ --data_root; the MMSU loader looks under $AA_DATA_ROOT/mmsu and
# falls back to config.MMSU_LOCAL_DIR ($AUDIO_ATTN_ROOT/data/mmsu). Both default to the same place.
export AA_DATA_ROOT="${AA_DATA_ROOT:-$AA_ROOT/data}"
export AUDIO_ATTN_ROOT="${AUDIO_ATTN_ROOT:-$AA_ROOT}"
export AA_LS="${AA_LS:-$AA_DATA_ROOT/benchmarks/librispeech/clean/test}"
export AA_LS_OTHER="${AA_LS_OTHER:-$AA_DATA_ROOT/benchmarks/librispeech/other/test}"
export AA_FLEURS="${AA_FLEURS:-$AA_DATA_ROOT/benchmarks/fleurs}"
export AA_FLEURS_LANGS="${AA_FLEURS_LANGS:-en_us}"
# TEDLIUM: one parquet file holding the 11 test talks whole (audio, text, speaker_id).
export AA_TEDLIUM="${AA_TEDLIUM:-$AA_DATA_ROOT/benchmarks/tedlium_long/data/test.parquet}"

# Models. Public Hugging Face identifiers; HF_HOME is a local cache so runs stay offline.
export HF_HOME="${HF_HOME:-$AA_ROOT/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export AA_M3B="${AA_M3B:-Qwen/Qwen2.5-Omni-3B}"
export AA_M30B="${AA_M30B:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
export AA_VOXTRAL="${AA_VOXTRAL:-mistralai/Voxtral-Mini-3B-2507}"
# Phi-4 at the revision we used, as downloaded into HF_HOME by
#   hf download microsoft/Phi-4-multimodal-instruct --revision 93f923e1a7727d1c4f446756212d9d3e8fcc5d81
export AA_PHI4="${AA_PHI4:-$HF_HOME/hub/models--microsoft--Phi-4-multimodal-instruct/snapshots/93f923e1a7727d1c4f446756212d9d3e8fcc5d81}"
# asr_calib_wer.py reads the 3B from MODEL_DIR; asr_full_matrix.py reads it from AA_M3B.
# Keep them equal.
export MODEL_DIR="${MODEL_DIR:-$AA_M3B}"

# Third-party baseline weights that asr_full_matrix.py installs at startup (see README).
export AA_WEIGHTS_DIR="${AA_WEIGHTS_DIR:-$AA_ROOT/weights}"

# Outputs.
export RESULTS_DIR="${RESULTS_DIR:-$AA_ROOT/results}"
mkdir -p "$RESULTS_DIR"

# Do not write __pycache__ directories into the source tree.
export PYTHONDONTWRITEBYTECODE=1

# matplotlib writes to the home directory by default, which is read-only on some systems.
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"

unset _core_dir _site

echo "[core/env] AA_ROOT      $AA_ROOT"
echo "[core/env] AA_CODE      $AA_CODE"
echo "[core/env] AA_DATA_ROOT $AA_DATA_ROOT"
echo "[core/env] RESULTS_DIR  $RESULTS_DIR"
echo "[core/env] python       $(command -v "$AA_PYTHON" 2>/dev/null || echo "$AA_PYTHON")"
