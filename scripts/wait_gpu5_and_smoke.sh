#!/bin/bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
LOG="$ROOT/logs/full_w5_smoke.log"
echo "[$(date +%T)] waiting for GPU 5 to be released by current benchmark..." >> "$LOG"

while true; do
  used=$(nvidia-smi -i 5 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  bench_alive=0
  if ps -p 2148649 > /dev/null 2>&1; then bench_alive=1; fi
  if [ "$used" -lt 1000 ] && [ "$bench_alive" -eq 0 ]; then
    ok=1
    for i in 1 2 3; do
      sleep 10
      u2=$(nvidia-smi -i 5 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if [ "$u2" -ge 1000 ]; then ok=0; break; fi
    done
    if [ "$ok" -eq 1 ]; then break; fi
  fi
  sleep 15
done

echo "[$(date +%T)] GPU 5 free (used=${used} MiB). Starting smoke quantization on GPU 5." >> "$LOG"
export PYTHONPATH="$ROOT"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=5

"$ROOT/.venv/bin/python" -u scripts/run_full_quantization.py \
  --work-dir "$ROOT/full_quant_smoke_work" \
  --num-layers 1 \
  --n-wiki-train 16 --n-agent-train 16 \
  --n-wiki-sel 8 --n-agent-sel 8 \
  --fwd-batch-size 16 \
  --refine-steps 32 \
  --min-free-gib 25 >> "$LOG" 2>&1

"$ROOT/.venv/bin/python" scripts/smoke_check_export.py "$ROOT/full_quant_smoke_work" >> "$LOG" 2>&1
echo "[$(date +%T)] SMOKE_ALL_PASSED" >> "$LOG"
