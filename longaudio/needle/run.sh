#!/bin/bash
# Q21 RERUN-A item (c) Q13/F16 ("needle"): tab:longaudio, tab:multineedle and C1's needle paragraph re-run with the DEPLOYED
# Triage (universal prior + all-row Stage 2, label-free picks). PROTOCOL.txt in this directory. NOT a timing run: every number
# it reports is an accuracy or a token / forward count, so it may share a GPU.
# Launch from the repository root, with the RACE audio under $AA_DATA_ROOT (README.md in longaudio/):
#   bash longaudio/needle/run.sh selftest 0 && bash longaudio/needle/run.sh all 0
# Usage: bash longaudio/needle/run.sh selftest|cal|pick|long|multi|agg|all <gpu>      check <gpu> = CPU-only pre-check -> logs/meta_check.json
#   selftest  GPU, NEED_GB >= 56 (the eager audio encoder of the in-run prior fit)     ~10 min
#   cal       GPU, NEED_GB >= 32                                                     ~20 min
#   pick      CPU  (needle_pick.py: the label-free rule on cal)
#   long      GPU, NEED_GB >= 32                                                     ~5 h
#   multi     GPU, NEED_GB >= 32                                                     ~1-1.5 h
#   agg       CPU  (needle_agg.py)
#   all       cal, pick, long, multi, agg in order, skipping a phase that left its done marker; needs done_selftest
# Every GPU phase runs under memcap_run.py at NEED_GB/80 of an 80-GB GPU. NEED_GB defaults to the phase's minimum, and a
# smaller value stops the phase (exit 7). Foreground, resumable (one JSON per item, fingerprint-checked), non-zero exit on any
# failure or short count. Results and logs go to $RESULTS_DIR/needle (NEEDLE_OUT overrides it).
set -u
PHASE=${1:?usage: run.sh selftest|cal|pick|long|multi|agg|all|check <gpu>}
G=${2:?usage: run.sh <phase> <gpu>}
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)          # this folder: run.sh, PROTOCOL.txt and code/
AA_ROOT=${AA_ROOT:-$(cd "$D/../.." && pwd)}; export AA_ROOT
. "$AA_ROOT/core/env.sh" > /dev/null
O=${NEEDLE_OUT:-$RESULTS_DIR/needle}; R=$O/results
unset AA_FIT_N
export CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$D/code:$AA_CODE MPLCONFIGDIR=/tmp
[ "$PHASE" = check ] && export CUDA_VISIBLE_DEVICES=
PSHA1=cb521736b7cbadf8e89b9ac5c913d1eab56d4f19
PRIOR=$O/priors/universal_prior_qwen2_5_audio.npy   # the harness takes the prior only under the name it ran with
mkdir -p $R $O/logs $O/priors; [ -f $PRIOR ] || cp "$AA_ROOT/priors/qwen2_5_omni_3b.npy" $PRIOR
BASE="--model_id $AA_M3B --arch qwen2_5 --prior_npy $PRIOR --prior_sha1 $PSHA1 --outdir $R"
CMD_SELFTEST="python -u $D/code/memcap_run.py @FRAC@ $D/code/needle_q21.py --mode selftest $BASE"
CMD_CAL="python -u $D/code/memcap_run.py @FRAC@ $D/code/needle_q21.py --mode cal $BASE"
CMD_PICK="python -u $D/code/needle_pick.py --cal_dir $R/cal --out $R/picks.json --transfer_dur 1200"
CMD_LONG="python -u $D/code/memcap_run.py @FRAC@ $D/code/needle_q21.py --mode long $BASE --picks $R/picks.json"
CMD_MULTI="python -u $D/code/memcap_run.py @FRAC@ $D/code/needle_q21.py --mode multi $BASE --picks $R/picks.json"
CMD_AGG="python -u $D/code/needle_agg.py --R $R --out $R/agg.json"
ts() { date '+%F %T %Z'; }

# ---- after every finished phase: an md5 manifest of the results so far (our runs also mirrored it to a second host)
backup_step() {
  local ph=$1 man=$R/BACKUP_$1.md5
  (cd $R && find . -type f ! -name 'BACKUP_*' ! -name '*.tmp' -print | sort | xargs -r md5sum) > $man.tmp && mv $man.tmp $man
  echo "[backup] $ph manifest $(wc -l < $man) files, manifest md5 $(md5sum < $man | cut -c1-32) $(ts)" | tee -a $O/logs/backup.log
  return 0
}

if [ "$PHASE" = all ]; then
  [ -e $R/done_selftest ] || { echo "[needle] all: the selftest has not passed (no done_selftest); launch the selftest first"; exit 6; }
  echo "[needle] all start on $(hostname -s) GPU$G, NEED_GB ${NEED_GB:-unset} $(ts)"
  for ph in cal pick long multi agg; do
    if [ -e $R/done_$ph ]; then echo "[needle] $ph already done ($(cat $R/done_$ph))"; continue; fi
    bash $D/run.sh $ph $G; rc=$?
    [ $rc -eq 0 ] || { echo "[needle] all: phase $ph FAILED rc=$rc $(ts)"; exit $rc; }
  done
  echo "[needle] all phases done $(ts)"; exit 0
fi

# ---- GPU phases: the claim, the ceiling and the phase record
case $PHASE in
  selftest) MIN_GB=56 ;;          # PROTOCOL.txt section 6: the eager audio tower on the 226-s fit clips (racemech R8)
  cal|long|multi) MIN_GB=32 ;;    # sdpa throughout; the full-audio forward's bf16 logits at 30k positions are 8.5 GiB
  *) MIN_GB= ;;
esac
if [ -n "$MIN_GB" ]; then
  [[ "${NEED_GB:-}" =~ ^[0-9]+$ ]] || NEED_GB=$MIN_GB
  [ "$NEED_GB" -ge "$MIN_GB" ] || { echo "[needle] $PHASE: NEED_GB $NEED_GB is below this phase's $MIN_GB"; exit 7; }
  FRAC=$(python -c "print(round($NEED_GB / 80, 4))")
  echo "{\"phase\": \"$PHASE\", \"host\": \"$(hostname -s)\", \"gpu\": $G, \"NEED_GB\": $NEED_GB, \"memcap_frac\": $FRAC, \"start\": \"$(ts)\"}" >> $R/phases.jsonl
fi

# ---- meta.json: written once, before any result exists (needle_meta.py: split record, pre-run checks, environment) ----
# (check: the same code, written to logs/meta_check.json with its overlap plan under logs/overlap_check, and nothing else runs)
if [ "$PHASE" = check ]; then META_OUT=$O/logs/meta_check.json; OV=$O/logs/overlap_check; LG=$O/logs/check; else META_OUT=$R/meta.json; OV=$R/overlap; LG=$R/prerun; fi
if [ "$PHASE" = check ] || [ ! -s $R/meta.json ]; then
  if [ "$PHASE" != check ] && [ -n "$(ls $R/selftest/items $R/cal/items $R/long/items $R/multi/items 2>/dev/null | grep -F .json | head -1)" ]; then
    echo "[needle] results exist but meta.json does not: meta.json must precede every result; stopping"; exit 6
  fi
  export CMD_SELFTEST CMD_CAL CMD_PICK CMD_LONG CMD_MULTI CMD_AGG PRIOR PSHA1
  python -u $D/code/needle_meta.py --out $META_OUT --gpu $G --overlap_dir $OV --log_dir $LG --phase $PHASE; rc=$?
  if [ $rc -ne 0 ]; then echo "[needle] $(basename $META_OUT) FAILED rc=$rc"; rm -f $META_OUT.tmp; exit $rc; fi
  echo "[needle] $(basename $META_OUT) written $(ts)"
  [ "$PHASE" = check ] && { echo "[needle] check OK (fingerprints, article plan, prior sha1, data): $META_OUT"; exit 0; }
fi

count() { ls $R/$1/items/ 2>/dev/null | grep -c "^$2.*\.json$"; }
gpu_phase() {   # $1 phase, $2 command template, $3 item prefix, $4 expected count
  local cmd=${2//@FRAC@/$FRAC} n
  echo "[needle] $1 start (NEED_GB $NEED_GB, memcap $FRAC) $(ts)"
  echo "[needle] $1 command: $cmd" >> $O/logs/$1.log
  $cmd >> $O/logs/$1.log 2>&1; rc=$?
  tail -3 $O/logs/$1.log
  [ $rc -eq 0 ] || { echo "[needle] $1 FAILED rc=$rc $(ts)"; exit $rc; }
  n=$(count $1 $3)
  echo "[needle] $1 items $n (expected $4)"
  [ "$n" -eq "$4" ] || { echo "[needle] $1 count check FAILED"; exit 6; }
}

case $PHASE in
  selftest)
    gpu_phase selftest "$CMD_SELFTEST" selftest 1
    python -c "import json,sys; r=json.load(open('$R/selftest/items/selftest.json')); sys.exit(0 if r['pass'] is True else 1)" \
      || { echo "[needle] selftest record does not say pass"; exit 6; }
    [ -s $R/selftest/inrun_prior.npy ] && [ -s $R/selftest/inrun_prior.json ] || { echo "[needle] in-run prior missing"; exit 6; }
    ts > $R/done_selftest
    backup_step selftest
    ;;
  cal)
    [ -e $R/done_selftest ] || { echo "[needle] cal: no done_selftest"; exit 6; }
    gpu_phase cal "$CMD_CAL" cal_ 120
    ts > $R/done_cal
    backup_step cal
    ;;
  pick)
    [ -e $R/done_cal ] || { echo "[needle] pick: no done_cal"; exit 6; }
    $CMD_PICK > $R/pick.txt 2> $O/logs/pick.err; rc=$?
    [ $rc -eq 0 ] || { echo "[needle] pick FAILED rc=$rc"; tail -5 $O/logs/pick.err; exit $rc; }
    [ -s $R/picks.json ] || { echo "[needle] picks.json missing"; exit 6; }
    cat $R/pick.txt
    ts > $R/done_pick
    backup_step pick
    ;;
  long)
    [ -e $R/done_pick ] || { echo "[needle] long: no done_pick"; exit 6; }
    gpu_phase long "$CMD_LONG" long_ 1860
    ts > $R/done_long
    backup_step long
    ;;
  multi)
    [ -e $R/done_pick ] || { echo "[needle] multi: no done_pick"; exit 6; }
    gpu_phase multi "$CMD_MULTI" multi_ 500
    ts > $R/done_multi
    backup_step multi
    ;;
  agg)
    for ph in selftest cal pick long multi; do [ -e $R/done_$ph ] || { echo "[needle] agg: no done_$ph"; exit 6; }; done
    $CMD_AGG > $R/agg.txt 2> $O/logs/agg.err; rc=$?
    [ $rc -eq 0 ] || { echo "[needle] agg FAILED rc=$rc"; tail -5 $O/logs/agg.err; exit $rc; }
    python - > $R/meta_end.json <<EOF
import json, hashlib, time
m = json.load(open('$R/meta.json'))
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
drift = {k: v['file'] for k, v in m['loaded_modules'].items() if md5(v['file']) != v['md5']}
code_drift = {k: v for k, v in m['code_md5'].items() if md5('$D/code/' + k) != v}
json.dump({'end': time.strftime('%F %T %Z'), 'loaded_module_drift_since_start': drift, 'code_drift_since_start': code_drift,
           'run_sh_drift': md5('$D/run.sh') != m['run_sh_md5'], 'protocol_drift': md5('$D/PROTOCOL.txt') != m['protocol_md5'],
           'agg_json_md5': md5('$R/agg.json'), 'agg_txt_md5': md5('$R/agg.txt')}, open('/dev/stdout', 'w'), indent=1)
EOF
    ts > $R/done_agg
    backup_step agg
    echo "[needle] agg done $(ts)"
    ;;
  *) echo "unknown phase $PHASE"; exit 2 ;;
esac
exit 0
