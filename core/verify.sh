#!/bin/bash
# Evidence that the core runs.
#
#   bash core/verify.sh          CPU only. Loads no model, touches no GPU.
#   bash core/verify.sh --gpu    additionally runs (C) on multiple choice with the shipped
#                                Qwen 3B prior. Requires CUDA_VISIBLE_DEVICES to be set, so you
#                                choose the device rather than silently taking GPU 0.
set -u
cd "$(dirname "$0")"
. ./env.sh
PY="$AA_PYTHON"
# Clear any stale bytecode cache (env.sh already sets PYTHONDONTWRITEBYTECODE).
rm -rf __pycache__ ../priors/__pycache__
WANT_GPU=0
[ "${1:-}" = "--gpu" ] && WANT_GPU=1
FAIL=0
step() { echo; echo "================ $* ================"; }
chk()  { if [ "$1" -eq 0 ]; then echo "  -> ok"; else echo "  -> FAIL (exit $1)"; FAIL=1; fi; }

step "1. import every module in the core closure"
$PY - <<'EOF'
import os, sys
sys.path[:0] = [d for d in os.environ["AA_CODE"].split(os.pathsep) if d]
mods = ("config data_mmsu model_loader probe_learnability evict_final msweep_mcq "
        "early_cut_validate asr_nll ibm_baselines asr_full_matrix msweep_ablation "
        "asr_calib_wer pick_ops pick_ops_asr ops_table cross_type_universal "
        "integration_probefree").split()
bad = []
for m in mods:
    try:
        __import__(m); print("  OK   %s" % m)
    except Exception as e:
        bad.append(m); print("  FAIL %s: %s: %s" % (m, type(e).__name__, str(e)[:140]))
sys.exit(1 if bad else 0)
EOF
chk $?

step "2. --help on every entry point"
for e in train_prior.py screen_transfer.py calibrate_asr.py pick_ops.py pick_ops_asr.py ops_table.py run_mcq.py run_asr.py; do
  out=$($PY "$e" --help 2>&1); rc=$?
  echo "  $e  exit=$rc  $(echo "$out" | grep -m1 '^usage' || echo "$out" | head -1)"
  [ $rc -eq 0 ] || FAIL=1
done

step "3. the CUDA-only runners refuse to take a device they were not given"
for e in calibrate_asr.py run_asr.py; do
  out=$(env -u CUDA_VISIBLE_DEVICES $PY "$e" --arch qwen2_5 2>&1); rc=$?
  echo "  $e  exit=$rc  $(echo "$out" | grep -m1 'CUDA-only' || echo "$out" | head -1)"
  [ $rc -ne 0 ] || FAIL=1
done

step "4. selector contract tests (must pass)"
$PY test_pick_ops.py; chk $?
$PY test_pick_ops_asr.py; chk $?

step "5. selector + table over calibration grids"
GRIDS=$(mktemp -d)
trap 'rm -rf "$GRIDS" "${TMPDIR:-/tmp}/_core_prior_check.npy"' EXIT   # leave nothing behind
$PY - "$GRIDS" <<'EOF'
# Two SYNTHETIC grids, one per task, in the exact on-disk shape the real scripts write. They
# exist so the selector and the table can be exercised without a GPU; they are not measurements.
import json, sys, os
d = sys.argv[1]
R1 = [0.35, 0.50, 0.65, 0.85, 1.0]; R2 = [0.25, 0.35, 0.45, 0.65, 0.85]
DIV = {0.25: 0.22, 0.35: 0.14, 0.45: 0.06, 0.65: 0.03, 0.85: 0.01}
def mcq_split():
    sc = {f"{r1},{r2}": DIV[r2] for r1 in R1 for r2 in R2 if r2 <= r1 + 1e-9}
    gold = {k: 0.60 - v for k, v in sc.items()}
    return {"n": 50, "full": 1.0, "sc": sc, "gold_acc": gold, "gold_full": 0.60}
json.dump({"bench": "SYNTHETIC-mmsu", "arch": "qwen2_5", "R1_GRID": R1, "R2_GRID": R2,
           "cal": mcq_split(), "test": mcq_split(),
           "signal": "self-consistency: agreement with the model own full-audio answer",
           "NOTE": "synthetic fixture written by core/verify.sh, not a measurement"},
          open(os.path.join(d, "calib_qwen2_5_SYNTHETICmmsu.json"), "w"))
A1 = [0.70, 0.80, 0.85, 0.90, 0.95, 1.0]; A2 = [0.50, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
AW = {0.50: 0.31, 0.65: 0.18, 0.70: 0.11, 0.75: 0.07, 0.80: 0.05, 0.85: 0.03, 0.90: 0.02, 0.95: 0.01}
def asr_split():
    sc = {f"{r1},{r2}": AW[r2] for r1 in A1 for r2 in A2 if r2 <= r1 + 1e-9}
    return {"n": 20, "full_wer": 0.11, "hyps": [], "sc": sc, "gold": {k: v + 0.11 for k, v in sc.items()}}
json.dump({"bench": "SYNTHETIC-ls", "arch": "qwen2_5", "R1_GRID": A1, "R2_GRID": A2,
           "cal": asr_split(), "test": asr_split(),
           "NOTE": "synthetic fixture written by core/verify.sh, not a measurement"},
          open(os.path.join(d, "asr_calib_wer_SYNTHETICls.json"), "w"))
print("  wrote synthetic grids to", d)
EOF
echo "-- each grid's selector over it --"
for f in "$GRIDS"/*.json; do
  case "$(basename "$f")" in asr_calib_wer_*) sel=pick_ops_asr.py ;; *) sel=pick_ops.py ;; esac
  echo "  $(basename "$f")  ($sel)"; $PY "$sel" "$f" 2>&1 | sed 's/^/    /'
done
echo "-- ops_table over the directory --"
$PY ops_table.py "$GRIDS"; chk $?

step "6. data loaders (CPU decode, no model)"
$PY - <<'EOF'
import os, sys, numpy as np
sys.path[:0] = [d for d in os.environ["AA_CODE"].split(os.pathsep) if d]
from msweep_mcq import load_mmsu
tr, te = load_mmsu(os.environ["AA_DATA_ROOT"], 2, 2)
print("  MMSU  fit=%d eval=%d  first wav %s gold=%s" % (len(tr), len(te), tr[0]["wav"].shape, tr[0]["gold"]))
from asr_nll import load_ls
ls = load_ls(4)
print("  LibriSpeech rows=%d  first wav %s  text=%r" % (len(ls), np.asarray(ls[0][0]).shape, ls[0][1][:48]))
EOF
chk $?

step "7. the prior's solver, end to end on synthetic data"
$PY - <<'EOF'
import os, sys, numpy as np
sys.path[:0] = [d for d in os.environ["AA_CODE"].split(os.pathsep) if d]
from probe_learnability import ridge_fit, ridge_pred, spearman
rng = np.random.default_rng(0)
X = rng.normal(size=(600, 48)).astype(np.float32); wt = rng.normal(size=48).astype(np.float32)
y = (X @ wt + 0.2 * rng.normal(size=600)).astype(np.float32)
w = ridge_fit(X, y)
p = os.path.join(os.environ.get("TMPDIR", "/tmp"), "_core_prior_check.npy"); np.save(p, np.asarray(w, np.float32))
wl = np.load(p)
print("  ridge_fit -> %s%s ; saved/loaded as %s%s" % (type(w).__name__, tuple(w.shape), wl.dtype, wl.shape))
print("  rho(pred, y) = %+.4f ; max|torch-w minus npy-w| = %.2e"
      % (spearman(ridge_pred(wl, X), y), np.abs(ridge_pred(w, X) - ridge_pred(wl, X)).max()))
EOF
chk $?

step "8. the transfer screen: constant, target and reference value"
$PY - <<'EOF'
import os, sys, re, io
sys.path.insert(0, ".")
import aa_core
import screen_transfer as S
tgt = aa_core.code_path(S.TARGET)
print("  threshold      %.2f" % S.THRESHOLD)
print("  target script  %s" % os.path.relpath(tgt, os.environ["AA_ROOT"]))
src = io.open(tgt, encoding="utf-8").read()
assert "drift_L%d" in src and "(hL - h0).norm" in src, "target no longer computes the drift"
print("  target defines Delta_2 as (hL - h0).norm(dim=1) / (h0.norm(dim=1) + 1e-9), audio rows")
assert abs(S.THRESHOLD - 0.25) < 1e-9
EOF
chk $?

step "9. every shipped prior is loadable and usable"
$PY - <<'EOF'
import os, sys, glob, numpy as np
sys.path[:0] = [d for d in os.environ["AA_CODE"].split(os.pathsep) if d]
from probe_learnability import ridge_pred
hits = sorted(glob.glob(os.path.join(os.pardir, "priors", "*.npy")))
if not hits:
    print("  no prior shipped"); sys.exit(1)
for p in hits:
    w = np.load(p)
    D = w.shape[0] - 1
    base = os.path.basename(p)
    # The same shape contract msweep_ablation.py --prior_npy enforces: a 1-D float [w; b].
    assert w.ndim == 1 and np.issubdtype(w.dtype, np.floating), (base, w.shape, w.dtype)
    enc = np.random.default_rng(0).normal(size=(37, D)).astype(np.float32)   # 37 fake audio tokens
    s = ridge_pred(w, enc)
    print("  %s  dtype=%s  D+1=%d  ->  ridge_pred over 37 tokens: %d scores, "
          "range [%+.3f, %+.3f]" % (base, w.dtype, w.shape[0], len(s), s.min(), s.max()))
EOF
chk $?

if [ "$WANT_GPU" -eq 1 ]; then
  step "10. (C) multiple choice on a GPU, using the shipped Qwen 3B prior"
  if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "  SKIPPED: set CUDA_VISIBLE_DEVICES first so you choose the device."; FAIL=1
  else
    PRIOR="$AA_ROOT/priors/qwen2_5_omni_3b.npy"
    # A unique tag per run: msweep_ablation.py resumes from
    # <RESULTS_DIR>/ablnamed_<arch>_<bench><tag>_ckpt.json when one exists, so a fixed tag would
    # restore an earlier run's numbers instead of computing them.
    TAG="_verify$(date +%H%M%S)"
    echo "  device CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES   prior $PRIOR   out_tag $TAG"
    AA_ALLOW_NONSTANDARD_SPLIT=1 AA_SKIP_LOCAL_FIT=1 RESULTS_DIR="${RESULTS_DIR}" \
      $PY run_mcq.py --bench mmsu --model_id "$AA_M3B" --arch qwen2_5 --device cuda \
        --data_root "$AA_DATA_ROOT" --n_test 20 --L 2 --max_sec 20 --obs_rows text \
        --only full,random,stage1,stage12,nocut --prior_npy "$PRIOR" \
        --ops "aggressive:0.35,0.25" --out_tag "$TAG"
    chk $?
  fi
  step "11. (C) transcription on a GPU: the deployed arm against Stage-1 alone"
  # --only s1,s12 asks for neither vadnn nor wordonset, so their third-party weights in
  # $AA_WEIGHTS_DIR are not loaded and are not needed here. Ask for those arms and they will be.
  $PY run_asr.py --bench librispeech --arch qwen2_5 --tag verify$$ \
      --n_train 8 --n_test 4 --r1 0.85 --keeps 0.5 --cut_L 2 \
      --prior_target audio --obs_rows all --only s1,s12 --outdir "$RESULTS_DIR" 2>&1 \
    | grep -vE "pad_token_id|Loading checkpoint|image processor|rope_scaling|newly initialized|You should probably" \
    | tail -12
  chk ${PIPESTATUS[0]}

  step "12. (D) the transfer screen on a GPU"
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    $PY screen_transfer.py --arch qwen2_5 --model "$AA_M3B" --n 20 \
        --out "$RESULTS_DIR/screen_verify_qwen2_5.json" | tail -12
    # exit 1 from the screen means FAIL-the-model, not FAIL-the-test, so only a crash counts
    [ ${PIPESTATUS[0]:-0} -le 1 ] || FAIL=1
  fi
else
  step "GPU-dependent steps NOT run"
  echo "  re-run as 'bash core/verify.sh --gpu' with CUDA_VISIBLE_DEVICES set to exercise (C)."
fi

echo
if [ $FAIL -eq 0 ]; then echo "verify.sh: ALL CHECKS PASSED"; else echo "verify.sh: SOMETHING FAILED"; fi
exit $FAIL
