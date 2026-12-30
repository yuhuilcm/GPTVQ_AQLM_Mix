#!/usr/bin/env bash
# Usage: chain_speed_only.sh <wait_file> <model_dir> <out_json> <gpu>
set -euo pipefail
WAIT=$1; MODEL=$2; OUT=$3; GPU=$4
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
while [ ! -s "$WAIT" ]; do sleep 10; done
sleep 20
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
cd "$PLUGIN_DIR" && \
PATH="/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH" \
CUDA_HOME=/usr/local/cuda-13.0 \
TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions" \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH="$PLUGIN_DIR" CUDA_VISIBLE_DEVICES=$GPU \
/data/yuhui/envs/yuhui_gptvq/bin/python -u $ROOT/scripts/bench_gptvq_speed.py \
  --model "$MODEL" --skip-ppl --output "$OUT"
echo "SPEED_ONLY_DONE $OUT"
