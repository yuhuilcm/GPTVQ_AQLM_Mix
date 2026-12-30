#!/usr/bin/env bash
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
export PYTHONPATH="$ROOT" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[gpu4-chain] waiting for manual shard0 module rerun to exit and GPU 4 free ..." > logs/gpu4_chain.log
for i in $(seq 1 360); do
  if ! pgrep -f "run_module_ablation.py --device cuda:0 --shard 0 --num-shards 2" >/dev/null; then
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4 | tr -d ' ')
    if [ "$used" -lt 23500 ]; then
      break
    fi
  fi
  sleep 15
done

echo "[gpu4-chain] starting 3 layer-0 jobs on GPU 4 at $(date +%H:%M:%S)" >> logs/gpu4_chain.log
CUDA_VISIBLE_DEVICES=4 "$ROOT/.venv/bin/python" -u scripts/run_layer_block_validation.py \
  --start-layer 0 --num-layers 1 --n-train 64 --batch-size 2 --min-free-gib 6.0 \
  --jobs-json configs/layer0_jobs.json \
  --only-tags l0_base_s4_wiki,l0_base_s4_mix,l0_s16_refine_mix \
  --out-root "$ROOT/results/layer0_validation" --device cuda:0 > logs/layer0_gpu4_retry.log 2>&1
echo "[gpu4-chain] layer-0 jobs exit=$? at $(date +%H:%M:%S)" >> logs/gpu4_chain.log

# Ensure orchestrator's short eval_aqlm_layer0 on GPU 4 (if any) is not running.
for i in $(seq 1 120); do
  if ! pgrep -f "scripts/eval_aqlm_layer0.py" >/dev/null; then
    break
  fi
  sleep 5
done

LROOT="$ROOT/results/layer0_validation/layers0_0"
echo "[gpu4-chain] starting partial-model NLL on GPU 4 at $(date +%H:%M:%S)" >> logs/gpu4_chain.log
CUDA_VISIBLE_DEVICES=4 "$ROOT/.venv/bin/python" -u scripts/run_partial_ppl.py \
  --job-dirs "$LROOT/l0_base_s4_wiki,$LROOT/l0_base_s4_mix,$LROOT/l0_s16_refine_mix" \
  --labels base_s4_wiki,base_s4_mix,s16_refine_mix \
  --num-layers 1 --windows 16 --agent-report-seqs 8 --batch-size 2 --device cuda:0 \
  --out-dir "$ROOT/results/partial_ppl_layer0_full" > logs/partial_ppl_layer0_gpu4.log 2>&1
echo "[gpu4-chain] partial PPL exit=$? at $(date +%H:%M:%S)" >> logs/gpu4_chain.log
