#!/usr/bin/env bash
# Usage: run_mmlu_pro_retry.sh MODEL_DIR SERVED_NAME SHORT_NAME PORT_BASE
set -uo pipefail
MODEL_DIR=$1; SERVED=$2; SHORT=$3; PORT_BASE=$4
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix

for attempt in $(seq 1 25); do
  # pick a GPU with >=30.2 GiB free among 1,2,3,4 (and 7 if free)
  FREE_GPU=""
  for g in 1 2 3 4; do
    mb=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$mb" -ge 30200 ]; then FREE_GPU=$g; break; fi
  done
  if [ -z "$FREE_GPU" ]; then
    echo "[$(date +%T)] attempt $attempt: no free GPU among 1-4, sleep 30s"
    sleep 30
    continue
  fi
  PORT=$((PORT_BASE + attempt))
  echo "[$(date +%T)] attempt $attempt: trying GPU $FREE_GPU port $PORT"
  if bash "$ROOT/scripts/run_mmlu_pro_one.sh" "$MODEL_DIR" "$SERVED" "$PORT" "$FREE_GPU" "$SHORT"; then
    echo "[$(date +%T)] MMLU_RETRY_SUCCESS $SHORT"
    exit 0
  fi
  echo "[$(date +%T)] attempt $attempt on GPU $FREE_GPU failed, sleeping 15s before retry..."
  sleep 15
done
echo "MMLU_RETRY_ALL_FAILED $SHORT"
exit 1
