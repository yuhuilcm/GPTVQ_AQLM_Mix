#!/usr/bin/env bash
# Self-healing supervisor for the three block4 summaries and partial-model NLL.
# Only runs fill-in jobs when no layer-quant / partial-PPL python job is currently active.
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
export PYTHONPATH="$ROOT" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BROOT="$ROOT/results/layer_blocks/layers0_3"
PPDIR="$ROOT/results/partial_ppl_blk4"

block_jobs() {
  local missing=""
  for t in blk4_base_s4_wiki blk4_base_s4_mix blk4_s16_refine_mix; do
    if [ ! -f "$BROOT/$t/summary.json" ]; then
      if [ -z "$missing" ]; then missing="$t"; else missing="$missing,$t"; fi
    fi
  done
  echo "$missing"
}

nll_missing() {
  local missing=""
  for l in blk_base_wiki blk_base_mix blk_enh_mix; do
    if [ ! -f "$PPDIR/${l}_w16_a8.json" ]; then
      if [ -z "$missing" ]; then missing="$l"; else missing="$missing,$l"; fi
    fi
  done
  echo "$missing"
}

wait_quiet() {
  for i in $(seq 1 240); do
    if ! pgrep -f "scripts/run_layer_block_validation.py" >/dev/null && ! pgrep -f "scripts/run_partial_ppl.py" >/dev/null; then
      return 0
    fi
    sleep 20
  done
}

pick_gpu() {
  for g in 7 4; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -d ' ')
    if [ "$used" -lt 24000 ]; then
      echo "$g"
      return 0
    fi
  done
  echo ""
}

echo "[supervisor] started at $(date +%H:%M:%S)" > logs/supervisor_block4.log
for pass in $(seq 1 20); do
  bmiss=$(block_jobs)
  nmiss=$(nll_missing)
  if [ -z "$bmiss" ] && [ -z "$nmiss" ]; then
    echo "[supervisor] ALL block4 summaries and NLL results present at $(date +%H:%M:%S)" >> logs/supervisor_block4.log
    exit 0
  fi

  # Give Chain A and Chain B time to run their own jobs first; only step in when quiet.
  wait_quiet
  sleep 15
  bmiss=$(block_jobs)
  nmiss=$(nll_missing)
  if [ -z "$bmiss" ] && [ -z "$nmiss" ]; then
    continue
  fi

  g=$(pick_gpu)
  if [ -z "$g" ]; then
    echo "[supervisor] no GPU with enough free memory, sleeping 60s (pass $pass)" >> logs/supervisor_block4.log
    sleep 60
    continue
  fi

  if [ -n "$bmiss" ]; then
    echo "[supervisor] pass $pass filling missing block tags [$bmiss] on GPU $g at $(date +%H:%M:%S)" >> logs/supervisor_block4.log
    CUDA_VISIBLE_DEVICES=$g "$ROOT/.venv/bin/python" -u scripts/run_layer_block_validation.py \
      --start-layer 0 --num-layers 4 --n-train 64 --batch-size 2 --min-free-gib 6.0 \
      --jobs-json configs/layer_block4_jobs.json --only-tags "$bmiss" \
      --out-root "$ROOT/results/layer_blocks" --device cuda:0 >> logs/supervisor_blk_fill.log 2>&1
    echo "[supervisor] block fill exit=$? at $(date +%H:%M:%S)" >> logs/supervisor_block4.log
    continue
  fi

  # All block summaries exist; fill missing NLL results one variant label at a time.
  wait_quiet
  g=$(pick_gpu)
  if [ -z "$g" ]; then
    sleep 60
    continue
  fi
  declare -A mapdir=( [blk_base_wiki]=blk4_base_s4_wiki [blk_base_mix]=blk4_base_s4_mix [blk_enh_mix]=blk4_s16_refine_mix )
  IFS=',' read -ra ml <<< "$nmiss"
  for lab in "${ml[@]}"; do
    d="${mapdir[$lab]}"
    echo "[supervisor] filling NLL for $lab on GPU $g at $(date +%H:%M:%S)" >> logs/supervisor_block4.log
    CUDA_VISIBLE_DEVICES=$g "$ROOT/.venv/bin/python" -u scripts/run_partial_ppl.py \
      --job-dirs "$BROOT/$d" --labels "$lab" \
      --num-layers 4 --windows 16 --agent-report-seqs 8 --batch-size 2 --device cuda:0 \
      --out-dir "$PPDIR" >> logs/supervisor_ppl_fill.log 2>&1
  done
done

echo "[supervisor] reached max passes" >> logs/supervisor_block4.log
