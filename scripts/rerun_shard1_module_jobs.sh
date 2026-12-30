#!/usr/bin/env bash
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
export PYTHONPATH="$ROOT" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[shard1-requeue] waiting for ALL STAGES FINISHED in main pipeline ..." > logs/shard1_requeue.log
for i in $(seq 1 480); do
  if grep -q "ALL STAGES FINISHED" logs/pipeline_module_layer0.log 2>/dev/null; then
    break
  fi
  sleep 15
done

echo "[shard1-requeue] starting shard 1 module rerun on GPU 7 at $(date +%H:%M:%S)" >> logs/shard1_requeue.log
CUDA_VISIBLE_DEVICES=7 "$ROOT/.venv/bin/python" -u scripts/run_module_ablation.py \
  --device cuda:0 --shard 1 --num-shards 2 > logs/module_ablation_s1_rerun.log 2>&1
echo "[shard1-requeue] finished exit=$? at $(date +%H:%M:%S)" >> logs/shard1_requeue.log
"$ROOT/.venv/bin/python" scripts/summarize_module_results.py > logs/summarize_module_after_s1.log 2>&1 || true
