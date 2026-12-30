#!/usr/bin/env bash
set -u
# Usage: launch_paired_job.sh <physical_gpu_id> <work_dir> [extra args for run_paired_quant.py...]
GPU_ID="$1"
WORK_DIR="$2"
shift 2

ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY=$ROOT/.venv/bin/python
mkdir -p "$WORK_DIR"

export PYTHONPATH="$ROOT"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for attempt in $(seq 1 20); do
  free_mib=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  echo "[$(date +%F\ %T)] attempt $attempt on GPU $GPU_ID (free ${free_mib} MiB), work_dir=$WORK_DIR" >> "$WORK_DIR/launcher.log"
  if [ "$free_mib" -lt 24000 ]; then
    echo "[$(date +%F\ %T)] free memory < 24 GiB, sleeping 120s" >> "$WORK_DIR/launcher.log"
    sleep 120
    continue
  fi
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" "$ROOT/scripts/run_paired_quant.py" \
    --work-dir "$WORK_DIR" \
    --device cuda:0 \
    --min-free-gib 20.0 \
    --resume \
    "$@" >> "$WORK_DIR/stdout.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ] && [ -f "$WORK_DIR/QUANT_DONE.json" ]; then
    echo "[$(date +%F\ %T)] SUCCESS" >> "$WORK_DIR/launcher.log"
    exit 0
  fi
  echo "[$(date +%F\ %T)] exited rc=$rc, retrying after 60s" >> "$WORK_DIR/launcher.log"
  sleep 60
done
echo "[$(date +%F\ %T)] FAILED after 20 attempts" >> "$WORK_DIR/launcher.log"
exit 1
