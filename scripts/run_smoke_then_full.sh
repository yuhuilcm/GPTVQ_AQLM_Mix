#!/bin/bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
LOG="$ROOT/logs/smoke_chain.log"
SMOKE_DIR="$ROOT/full_quant_smoke_work"
rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_DIR"

echo "[$(date +%T)] Waiting for GPU 5 to become idle (<1000 MiB used) before smoke..." >> "$LOG"
while true; do
  ok=1
  for i in 1 2 3 4; do
    used=$(nvidia-smi -i 5 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$used" -ge 1000 ]; then ok=0; break; fi
    sleep 5
  done
  if [ "$ok" -eq 1 ]; then break; fi
  sleep 10
done

echo "[$(date +%T)] GPU 5 idle. Running smoke (fwd_bs=4)..." >> "$LOG"
export PYTHONPATH="$ROOT"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=5

"$ROOT/.venv/bin/python" -u scripts/run_full_quantization.py \
  --work-dir "$SMOKE_DIR" \
  --num-layers 1 \
  --n-wiki-train 8 --n-agent-train 8 \
  --n-wiki-sel 4 --n-agent-sel 4 \
  --fwd-batch-size 4 \
  --refine-steps 32 \
  --min-free-gib 5 >> "$LOG" 2>&1

"$ROOT/.venv/bin/python" scripts/smoke_check_export.py "$SMOKE_DIR" >> "$LOG" 2>&1
echo "[$(date +%T)] SMOKE_ALL_PASSED" >> "$LOG"
echo "OK" > "$SMOKE_DIR/SMOKE_OK"

echo "[$(date +%T)] Starting full 64-layer quantization pipeline on GPU 5..." >> "$LOG"
exec bash "$ROOT/scripts/launch_full_quant.sh"
