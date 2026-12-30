#!/usr/bin/env bash
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
export PYTHONPATH="$ROOT" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[chainB] waiting for shard1 module requeue to finish ..." > logs/chainB.log
for i in $(seq 1 360); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 7 | tr -d ' ')
  if ! pgrep -f "run_module_ablation.py --device cuda:0 --shard 1 --num-shards 2" >/dev/null && [ "$used" -lt 23500 ]; then
    break
  fi
  sleep 15
done

echo "[chainB] running block4 enhanced job on GPU 7 at $(date +%H:%M:%S)" >> logs/chainB.log
CUDA_VISIBLE_DEVICES=7 "$ROOT/.venv/bin/python" -u scripts/run_layer_block_validation.py \
  --start-layer 0 --num-layers 4 --n-train 64 --batch-size 2 --min-free-gib 6.0 \
  --jobs-json configs/layer_block4_jobs.json \
  --only-tags blk4_s16_refine_mix \
  --out-root "$ROOT/results/layer_blocks" --device cuda:0 > logs/chainB_blk_job.log 2>&1
echo "[chainB] block4 enhanced exit=$? at $(date +%H:%M:%S)" >> logs/chainB.log

BROOT="$ROOT/results/layer_blocks/layers0_3"
PPDIR="$ROOT/results/partial_ppl_blk4"

CUDA_VISIBLE_DEVICES=7 "$ROOT/.venv/bin/python" -u scripts/run_partial_ppl.py \
  --job-dirs "$BROOT/blk4_s16_refine_mix" \
  --labels blk_enh_mix \
  --num-layers 4 --windows 16 --agent-report-seqs 8 --batch-size 2 --device cuda:0 \
  --out-dir "$PPDIR" > logs/chainB_ppl_first.log 2>&1
echo "[chainB] first partial PPL exit=$? at $(date +%H:%M:%S)" >> logs/chainB.log

for i in $(seq 1 360); do
  if [ -f "$ROOT/results/layer_blocks/CHAIN_A_BLOCKS_DONE" ]; then
    break
  fi
  sleep 15
done

CUDA_VISIBLE_DEVICES=7 "$ROOT/.venv/bin/python" -u scripts/run_partial_ppl.py \
  --job-dirs "$BROOT/blk4_base_s4_wiki,$BROOT/blk4_base_s4_mix,$BROOT/blk4_s16_refine_mix" \
  --labels blk_base_wiki,blk_base_mix,blk_enh_mix \
  --num-layers 4 --windows 16 --agent-report-seqs 8 --batch-size 2 --device cuda:0 \
  --out-dir "$PPDIR" > logs/chainB_ppl_rest.log 2>&1
echo "[chainB] rest partial PPL exit=$? at $(date +%H:%M:%S)" >> logs/chainB.log
echo "[chainB] ALL DONE at $(date +%H:%M:%S)" >> logs/chainB.log
