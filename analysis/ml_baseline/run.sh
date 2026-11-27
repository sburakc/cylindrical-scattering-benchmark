#!/bin/bash
# Learned baseline, main run: two seeds IN SEQUENCE (not at the same time), nice 10. After an interruption the same command is run
# again: each seed resumes from its checkpoint, a finished seed is skipped (its result file says "done").
# Usage: bash run.sh <data_folder>   (absolute path; the folder written by prepare_ygeo.py)
#        in the background: nohup bash run.sh <folder> > <folder>/run.log 2>&1 &
# Interpreter: $PYTHON (default python3), with PyTorch and the Apple MPS device. Results: ${CYLSCAT_ANALYSIS_OUT:-analysis/output}/ml_baseline.
set -u
VK="$1"
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
OUT="${CYLSCAT_ANALYSIS_OUT:-../output}/ml_baseline"
case "$(uname -s)" in
  Darwin) TIMER="/usr/bin/time -l" ;;
  *) if [ -x /usr/bin/time ]; then TIMER="/usr/bin/time -v"; else TIMER=""; fi ;;
esac
for T in 0 1; do
  if [ -f "$OUT/ygeo_seed${T}.json" ] && grep -q '"status": "done"' "$OUT/ygeo_seed${T}.json"; then
    echo "$(date '+%F %T') seed $T already finished, skipped"; continue
  fi
  if [ "$(uname -s)" = "Darwin" ]; then                 # macOS memory pressure: wait while the free-memory level is below 40 %
    L=$(sysctl -n kern.memorystatus_level)
    while [ "$L" -lt 40 ]; do echo "$(date '+%F %T') memorystatus $L < 40, waiting 5 min"; sleep 300; L=$(sysctl -n kern.memorystatus_level); done
  else
    L="n/a"
  fi
  echo "$(date '+%F %T') seed $T starting (memorystatus $L)"
  $TIMER nice -n 10 "$PY" train_fno_ygeo.py "$VK" --seed "$T" --epochs 100 > "$VK/log_seed${T}.txt" 2>&1
  echo "$(date '+%F %T') seed $T exit code $?"
done
echo "$(date '+%F %T') run finished"
