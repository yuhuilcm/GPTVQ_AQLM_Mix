#!/usr/bin/env bash
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
export PYTHONPATH="$ROOT" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[chainA] start at $(date +%H:%M:%S)" > logs/chainA.log
for i in $(seq 1 120); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4 | tr -d ' ')
  if [ "$used" -lt 23500 ] && ! pgrep -f "run_layer_block_validation.py" >/dev/null; then
    break
  fi
  sleep 15
done

CUDA_VISIBLE_DEVICES=4 "$ROOT/.venv/bin/python" -u scripts/run_layer_block_validation.py \
  --start-layer 0 --num-layers 1 --n-train 64 --batch-size 2 --min-free-gib 6.0 \
  --jobs-json configs/layer0_jobs.json \
  --only-tags l0_base_s4_wiki,l0_base_s4_mix,l0_s16_refine_mix \
  --out-root "$ROOT/results/layer0_validation" --device cuda:0 > logs/chainA_layer0.log 2>&1
echo "[chainA] layer0 exit=$? at $(date +%H:%M:%S)" >> logs/chainA.log

CUDA_VISIBLE_DEVICES=4 "$ROOT/.venv/bin/python" -u scripts/run_layer_block_validation.py \
  --start-layer 0 --num-layers 4 --n-train 64 --batch-size 2 --min-free-gib 6.0 \
  --jobs-json configs/layer_block4_jobs.json --only-tags __none__ \
  --out-root "$ROOT/results/layer_blocks" --device cuda:0 > logs/chainA_blk_prewarm.log 2>&1
echo "[chainA] blk4 prewarm exit=$? at $(date +%H:%M:%S)" >> logs/chainA.log

CUDA_VISIBLE_DEVICES=4 "$ROOT/.venv/bin/python" -u scripts/run_layer_block_validation.py \
  --start-layer 0 --num-layers 4 --n-train 64 --batch-size 2 --min-free-gib 6.0 \
  --jobs-json configs/layer_block4_jobs.json \
  --only-tags blk4_base_s4_wiki,blk4_base_s4_mix \
  --out-root "$ROOT/results/layer_blocks" --device cuda:0 > logs/chainA_blk_jobs.log 2>&1
echo "[chainA] blk4 jobs exit=$? at $(date +%H:%M:%S)" >> logs/chainA.log

touch "$ROOT/results/layer_blocks/CHAIN_A_BLOCKS_DONE"
echo "[chainA] ALL DONE at $(date +%H:%M:%S)" >> logs/chainA.log
