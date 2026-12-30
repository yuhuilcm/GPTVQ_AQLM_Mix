#!/usr/bin/env bash
# Orchestrate small-scale algorithm effect validation on physical GPUs 4 and 7 only.
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$ROOT"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs results

echo "[pipeline] waiting for Hessian manifest ..." >> logs/pipeline_module_layer0.log
while [ ! -f "$ROOT/cache/module_hessians/manifest.json" ]; do
  sleep 10
done
echo "[pipeline] Hessian manifest ready at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log

wait_for_gpu() {
  local gpu=$1
  local tries=0
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" | tr -d ' ')
    if [ "$used" -lt 24500 ]; then
      return 0
    fi
    tries=$((tries+1))
    echo "[pipeline] GPU $gpu used ${used} MiB too high, waiting 30s (try $tries)" >> logs/pipeline_module_layer0.log
    if [ "$tries" -gt 60 ]; then
      echo "[pipeline] GPU $gpu never became free enough" >> logs/pipeline_module_layer0.log
      return 1
    fi
    sleep 30
  done
}

# Stage 0: AQLM module-level reference on GPU 4 and layer-0 teacher cache prewarm on GPU 7.
(
  if wait_for_gpu 4; then
    CUDA_VISIBLE_DEVICES=4 "$PY" -u scripts/eval_aqlm_module_h.py > logs/eval_aqlm_module_h.log 2>&1
    echo "[pipeline] eval_aqlm_module_h exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_aqlm=$!

(
  if wait_for_gpu 7; then
    CUDA_VISIBLE_DEVICES=7 "$PY" -u scripts/run_layer_block_validation.py \
      --start-layer 0 --num-layers 1 --n-train 64 --batch-size 2 \
      --jobs-json configs/layer0_jobs.json --only-tags __none__ \
      --out-root "$ROOT/results/layer0_validation" --device cuda:0 > logs/layer0_prewarm.log 2>&1
    echo "[pipeline] layer0 prewarm exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_prewarm=$!

wait $p_aqlm || true
wait $p_prewarm || true

# Stage 1: module ablation sharded across GPU 4 and GPU 7.
(
  if wait_for_gpu 4; then
    CUDA_VISIBLE_DEVICES=4 "$PY" -u scripts/run_module_ablation.py \
      --device cuda:0 --shard 0 --num-shards 2 > logs/module_ablation_s0.log 2>&1
    echo "[pipeline] module ablation shard0 exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_m0=$!

(
  if wait_for_gpu 7; then
    CUDA_VISIBLE_DEVICES=7 "$PY" -u scripts/run_module_ablation.py \
      --device cuda:0 --shard 1 --num-shards 2 > logs/module_ablation_s1.log 2>&1
    echo "[pipeline] module ablation shard1 exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_m1=$!

wait $p_m0 || true
wait $p_m1 || true

"$PY" scripts/summarize_module_results.py > logs/summarize_module.log 2>&1 || true
echo "[pipeline] module ablation summarization done at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log

# Stage 2: layer-0 true-sequential validation (6 recipes, 3 per GPU).
(
  if wait_for_gpu 4; then
    CUDA_VISIBLE_DEVICES=4 "$PY" -u scripts/run_layer_block_validation.py \
      --start-layer 0 --num-layers 1 --n-train 64 --batch-size 2 \
      --jobs-json configs/layer0_jobs.json \
      --only-tags l0_base_s4_wiki,l0_base_s4_mix,l0_s16_refine_mix \
      --out-root "$ROOT/results/layer0_validation" --device cuda:0 > logs/layer0_gpu4.log 2>&1
    echo "[pipeline] layer0 gpu4 worker exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_l4=$!

(
  if wait_for_gpu 7; then
    CUDA_VISIBLE_DEVICES=7 "$PY" -u scripts/run_layer_block_validation.py \
      --start-layer 0 --num-layers 1 --n-train 64 --batch-size 2 \
      --jobs-json configs/layer0_jobs.json \
      --only-tags l0_base_s4_agent,l0_s16_mix,l0_s16_refine_wiki \
      --out-root "$ROOT/results/layer0_validation" --device cuda:0 > logs/layer0_gpu7.log 2>&1
    echo "[pipeline] layer0 gpu7 worker exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_l7=$!

wait $p_l4 || true
wait $p_l7 || true

# Stage 3: AQLM layer-0 reference and partial-model NLL probe.
(
  if wait_for_gpu 4; then
    CUDA_VISIBLE_DEVICES=4 "$PY" -u scripts/eval_aqlm_layer0.py \
      --teacher-ref "$ROOT/results/layer0_validation/layers0_0/teacher_ref_bs2.pt" \
      --device cuda:0 > logs/eval_aqlm_layer0.log 2>&1
    echo "[pipeline] eval_aqlm_layer0 exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_al0=$!

(
  if wait_for_gpu 7; then
    CUDA_VISIBLE_DEVICES=7 "$PY" -u scripts/run_partial_ppl.py \
      --job-dirs "$ROOT/results/layer0_validation/layers0_0/l0_base_s4_mix,$ROOT/results/layer0_validation/layers0_0/l0_s16_refine_mix" \
      --labels base_s4_mix,s16_refine_mix \
      --num-layers 1 --windows 16 --agent-report-seqs 8 --batch-size 2 --device cuda:0 \
      --out-dir "$ROOT/results/partial_ppl_layer0" > logs/partial_ppl_layer0.log 2>&1
    echo "[pipeline] partial PPL layer0 exit=$? at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
  fi
) &
p_pp=$!

wait $p_al0 || true
wait $p_pp || true

echo "[pipeline] ALL STAGES FINISHED at $(date +%H:%M:%S)" >> logs/pipeline_module_layer0.log
