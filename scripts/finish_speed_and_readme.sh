#!/bin/bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
WORK_DIR="$ROOT/full_quant_work"
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
PY_VLLM=/data/yuhui/envs/yuhui_gptvq/bin/python
PY_ALGO="$ROOT/.venv/bin/python"

echo "[$(date +%T)] Waiting for post pipeline PID 2482439 to exit..."
while kill -0 2482439 2>/dev/null; do
  sleep 15
done

echo "[$(date +%T)] Waiting for GPU 5 free memory >= 22 GiB..."
while true; do
  ok=1
  for i in 1 2 3; do
    f=$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$f" -lt 22528 ]; then ok=0; break; fi
    sleep 10
  done
  if [ "$ok" -eq 1 ]; then break; fi
  sleep 10
done

FINAL_DIR=$(cat "$WORK_DIR/FINAL_DIR.txt")
START_DT=$(date -d "@$(cat "$WORK_DIR/QUANT_START_EPOCH")" '+%F %T')
END_DT=$(date -d "@$(stat -c %Y "$WORK_DIR/QUANT_DONE.json")" '+%F %T')

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions"
export PYTHONPATH="$PLUGIN_DIR"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH"
export CUDA_VISIBLE_DEVICES=5

echo "[$(date +%T)] Running fixed vLLM speed bench for our model..."
(cd "$PLUGIN_DIR" && "$PY_VLLM" -u "$ROOT/scripts/bench_gptvq_speed.py" \
  --model "$FINAL_DIR" --output "$WORK_DIR/vllm_speed_ours.json") \
  > "$WORK_DIR/vllm_speed_ours.log" 2>&1 || echo "ours speed bench failed"

sleep 10

echo "[$(date +%T)] Running fixed vLLM speed bench for baseline w3-agent-int8..."
(cd "$PLUGIN_DIR" && "$PY_VLLM" -u "$ROOT/scripts/bench_gptvq_speed.py" \
  --model /data/models/qwen3.8-27b-gptvq-w3-agent-vqexport-int8-20261214 \
  --output "$WORK_DIR/vllm_speed_baseline_w3agent.json") \
  > "$WORK_DIR/vllm_speed_baseline_w3agent.log" 2>&1 || echo "baseline speed bench failed"

"$PY_ALGO" "$ROOT/scripts/write_model_readme.py" \
  --work-dir "$WORK_DIR" --final-dir "$FINAL_DIR" \
  --start-datetime "$START_DT" --end-datetime "$END_DT"

touch "$WORK_DIR/ALL_FINALIZED"
echo "[$(date +%T)] ALL_FINALIZED -> $FINAL_DIR"
