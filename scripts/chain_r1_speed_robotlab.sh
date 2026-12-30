#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
MODEL=$ROOT/eval_models/r1_best_v2
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm

while [ ! -s "$ROOT/eval_models/r1_best_v2_ppl.json" ]; do sleep 15; done
echo "[$(date +%T)] r1_best_v2 PPL ready, running speed bench on GPU 4 ..."

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions"
export PYTHONPATH="$PLUGIN_DIR"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH"

(cd "$PLUGIN_DIR" && CUDA_VISIBLE_DEVICES=4 /data/yuhui/envs/yuhui_gptvq/bin/python -u \
  $ROOT/scripts/bench_gptvq_speed.py --model "$MODEL" --skip-ppl --output $ROOT/eval_models/r1_best_v2_speed.json) \
  > $ROOT/eval_models/r1_best_v2_speed.log 2>&1

echo "[$(date +%T)] speed bench done, running robot_lab on GPU 4 ..."
sleep 15
bash $ROOT/scripts/run_gptvq_robotlab.sh "$MODEL" r1-best-e2ecs 18399 4 $ROOT/eval_models/robotlab_r1_gpu4
