#!/bin/bash
# RERUN-A needle CPU smoke (NOT a result): pass 1 = selftest -> cal -> pick -> long -> multi -> agg on 8-s articles, a 2x2 grid and
# 1 item per cell (/tmp/nd_smoke, maxpos 800: the ordinary paths); pass 2 = the clamp pass (/tmp/nd_smoke_clamp, maxpos 380,
# hand-set picks: context overflow and shortlist clamp) and clamp_check, which asserts both passes record by record and agg's
# tallies. CUDA hidden, 8 threads, nice 19 / ionice idle. Usage: bash longaudio/needle/smoke/run_smoke.sh
# (SMOKE_PHASES="clamp_setup clamp_long clamp_multi clamp_agg clamp_check" re-runs pass 2 alone on an existing pass 1)
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)       # longaudio/needle
AA_ROOT=${AA_ROOT:-$(cd "$D/../.." && pwd)}; export AA_ROOT
. "$AA_ROOT/core/env.sh" > /dev/null
unset AA_FIT_N
export CUDA_VISIBLE_DEVICES= PYTHONPATH=$D/code:$AA_CODE MPLCONFIGDIR=/tmp SMOKE_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PHASES=${SMOKE_PHASES:-selftest cal pick long multi agg clamp_setup clamp_long clamp_multi clamp_agg clamp_check}
case " $PHASES " in *" selftest "*) rm -rf /tmp/nd_smoke /tmp/nd_smoke_clamp; mkdir -p /tmp/nd_smoke ;; esac
echo "[smoke] start $(hostname -s) $(date '+%F %T %Z') phases: $PHASES"
for ph in $PHASES; do
  echo "[smoke] $ph $(date '+%F %T %Z')"
  nice -n 19 ionice -c3 python -u $D/smoke/smoke_cpu.py $ph; rc=$?
  [ $rc -eq 0 ] || { echo "[smoke] $ph FAILED rc=$rc $(date '+%F %T %Z')"; exit $rc; }
done
echo "[smoke] files:"; (cd /tmp && find nd_smoke nd_smoke_clamp -type f 2>/dev/null | sort | sed -n '1,80p')
echo "[smoke] ALL OK $(date '+%F %T %Z')"
