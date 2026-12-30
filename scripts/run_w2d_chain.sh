#!/usr/bin/env bash
set -uo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
TAG=W2D_s16_idx8d05_m15
WDIR=$ROOT/full_ptq_runs_wave2/$TAG/work
FINAL=$ROOT/eval_models/$TAG-v2
GPU=5
mkdir -p "$WDIR"

export PYTHONPATH="$ROOT:$ROOT/gptvq_quant/gptvq"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU

for attempt in 1 2 3 4 5; do
  echo "[$(date +%T)] W2D quant attempt $attempt" >> "$WDIR/chain.log"
  (cd "$ROOT" && "$ROOT/.venv/bin/python" scripts/run_pure_ptq_quant.py \
    --work-dir "$WDIR" --num-layers 64 \
    --fwd-batch-size 4 --h-batch-size 4 \
    --nsamples 128 --n-sel 32 --seed 0 --refine-steps 0 --resume \
    --scale-n-bits 16 --index-opt-sweeps 8 --index-opt-damp 0.05 \
    --idx-agent-ratio 0.15 --percdamp 0.01 \
    --device cuda:0 >> "$WDIR/launcher.log" 2>&1)
  rc=$?
  ok=1
  for i in $(seq 0 63); do
    f=$(printf "%s/v1_shards/layers_%04d.safetensors" "$WDIR" "$i")
    [ -f "$f" ] || ok=0
  done
  echo "[$(date +%T)] W2D attempt $attempt rc=$rc ok=$ok" >> "$WDIR/chain.log"
  if [ "$rc" -eq 0 ] && [ "$ok" -eq 1 ]; then break; fi
  sleep 30
done

(cd "$ROOT" && "$ROOT/.venv/bin/python" scripts/assemble_and_compress.py \
  --work-dir "$WDIR" --final-dir "$FINAL" --expected-layers 64 > "$WDIR/assemble.log" 2>&1)
rc=$?
echo "[$(date +%T)] W2D assemble rc=$rc" >> "$WDIR/chain.log"
if [ "$rc" -ne 0 ]; then exit 1; fi

(cd "$ROOT" && "$ROOT/.venv/bin/python" scripts/eval_v2_ppl.py \
  --model-dirs "$FINAL" --device cuda:0 \
  --out-json "$WDIR/ppl_v2.json" > "$WDIR/ppl_v2.log" 2>&1)
echo "[$(date +%T)] W2D PPL eval rc=$?" >> "$WDIR/chain.log"

(cd "$ROOT" && "$ROOT/.venv/bin/python" scripts/eval_ood_nll.py \
  --shard-dirs "$WDIR/v1_shards" --device cuda:0 \
  --out-json "$WDIR/ood_check.json" > "$WDIR/ood_check.log" 2>&1)
echo "[$(date +%T)] W2D OOD eval rc=$?" >> "$WDIR/chain.log"
touch "$WDIR/CHAIN_DONE"
