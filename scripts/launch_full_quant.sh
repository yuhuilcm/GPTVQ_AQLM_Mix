#!/bin/bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
WORK_DIR="$ROOT/full_quant_work"
mkdir -p "$WORK_DIR" "$ROOT/logs"
cd "$ROOT"

export PYTHONPATH="$ROOT"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=5

wait_free_mem() {
  local need_mib=$1
  while true; do
    ok=1
    for i in 1 2 3; do
      free_mib=$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
      if [ "$free_mib" -lt "$need_mib" ]; then ok=0; break; fi
      sleep 10
    done
    if [ "$ok" -eq 1 ]; then break; fi
    sleep 10
  done
}

if [ ! -f "$WORK_DIR/QUANT_START_EPOCH" ]; then
  date +%s > "$WORK_DIR/QUANT_START_EPOCH"
fi

for attempt in $(seq 1 12); do
  wait_free_mem 21504
  echo "[$(date +%T)] Starting full quantization attempt $attempt on GPU 5" >> "$WORK_DIR/launcher.log"
  if "$ROOT/.venv/bin/python" -u scripts/run_full_quantization.py \
      --work-dir "$WORK_DIR" \
      --num-layers 64 \
      --n-wiki-train 128 --n-agent-train 128 \
      --n-wiki-sel 32 --n-agent-sel 32 \
      --fwd-batch-size 4 \
      --refine-steps 32 \
      --ckpt-every 4 \
      --min-free-gib 20 \
      --resume >> "$WORK_DIR/launcher.log" 2>&1; then
    echo "[$(date +%T)] Full quantization succeeded on attempt $attempt" >> "$WORK_DIR/launcher.log"
    bash "$ROOT/scripts/run_post_quant_pipeline.sh" "$WORK_DIR" >> "$WORK_DIR/post_pipeline.log" 2>&1
    exit 0
  else
    echo "[$(date +%T)] Attempt $attempt exited non-zero; will resume from last checkpoint after memory recovers" >> "$WORK_DIR/launcher.log"
    sleep 30
  fi
done

echo "[$(date +%T)] Full quantization FAILED after 12 attempts" >> "$WORK_DIR/launcher.log"
exit 1
