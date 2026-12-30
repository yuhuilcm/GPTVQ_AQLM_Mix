#!/bin/bash
set -u
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
PYV=/data/yuhui/envs/yuhui_gptvq/bin/python
PYQ=$ROOT/.venv/bin/python

wait_gpu5_clean() {
  while true; do
    used=$(nvidia-smi -i 5 --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -lt 1000 ]; then break; fi
    sleep 15
  done
  sleep 5
}

run_speed() {
  local mdir=$1
  local out=$2
  local log=$3
  CUDA_VISIBLE_DEVICES=5 CUDA_HOME=/usr/local/cuda-13.0 \
  PATH=/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH \
  TORCH_EXTENSIONS_DIR=$PLUGIN_DIR/.cache/torch_extensions \
  PYTHONPATH=$PLUGIN_DIR \
  VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  $PYV scripts/bench_gptvq_speed.py --model "$mdir" --skip-ppl --output "$out" > "$log" 2>&1
  echo "speed $(basename $mdir) rc=$?"
}

wait_gpu5_clean
echo "[$(date +%T)] === Stage 1: speed W3F ==="
run_speed "$ROOT/eval_models/W3F_seq_base_gs10s16-v2" "$ROOT/results/speed_W3F_gpu5.json" "$ROOT/logs/speed_W3F_gpu5.log"
wait_gpu5_clean
echo "[$(date +%T)] === Stage 1b: speed B0 ==="
run_speed "$ROOT/eval_models/Qwen3.8-27B-GPTVQ-w3-B0-s4-bf16emb" "$ROOT/results/speed_B0_gpu5.json" "$ROOT/logs/speed_B0_gpu5.log"
wait_gpu5_clean

echo "[$(date +%T)] === Stage 2: quant W4A ==="
WDIR=$ROOT/full_ptq_wave4/W4A/work
mkdir -p "$WDIR"
PY_ENV="PYTHONPATH=$ROOT:$ROOT/gptvq_quant/gptvq HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=5 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16"
env $PY_ENV $PYQ scripts/run_pure_ptq_quant.py \
  --work-dir "$WDIR" --num-layers 64 --fwd-batch-size 4 --h-batch-size 4 \
  --nsamples 256 --n-sel 32 --seed 0 --refine-steps 0 \
  --scale-n-bits 16 --percdamp 0.025 --true-sequential \
  --index-opt-method gs --index-opt-sweeps 12 --index-opt-damp 0.06 \
  --resume --device cuda:0 >> "$WDIR/launcher.log" 2>&1
rc=$?
echo "[$(date +%T)] quant rc=$rc"

if [ "$rc" -eq 0 ]; then
  SHARDS=$WDIR/v1_shards
  FDIR=$ROOT/eval_models/W4A-v2
  echo "[$(date +%T)] === OOD eval ==="
  env $PY_ENV $PYQ scripts/eval_ood_nll.py --shard-dirs "$SHARDS" --device cuda:0 --out-json "$WDIR/ood.json" > "$WDIR/ood.log" 2>&1
  echo "[$(date +%T)] === Assemble ==="
  env $PY_ENV $PYQ scripts/assemble_and_compress.py --work-dir "$WDIR" --final-dir "$FDIR" --expected-layers 64 > "$WDIR/assemble.log" 2>&1
  arc=$?
  echo "[$(date +%T)] assemble rc=$arc"
  if [ "$arc" -eq 0 ] && [ -f "$FDIR/model.safetensors" ]; then
    rm -rf "$WDIR/v1_full"
    chmod 644 "$FDIR/model.safetensors"
    echo "[$(date +%T)] === PPL eval ==="
    env $PY_ENV $PYQ scripts/eval_v2_ppl.py --model-dirs "$FDIR" --device cuda:0 --out-json "$WDIR/ppl_v2.json" > "$WDIR/ppl_v2.log" 2>&1
    echo "[$(date +%T)] PPL result: $(cat $WDIR/ppl_v2.json 2>/dev/null)"
    rm -rf "$WDIR/v1_shards" "$WDIR/state_hidden.pt"
    # Speed bench W4A then MMLU on GPU 5 (clean check between)
    wait_gpu5_clean
    echo "[$(date +%T)] === Speed W4A ==="
    run_speed "$FDIR" "$ROOT/results/speed_W4A.json" "$ROOT/logs/speed_W4A.log"
    wait_gpu5_clean
    echo "[$(date +%T)] === MMLU W4A ==="
    bash scripts/run_mmlu_pro_one.sh "$FDIR" qwen38-w4a 8036 5 w4a_gpu5 > "$ROOT/mmlu_pro_w4a.log" 2>&1
    grep "总分=" "$ROOT/mmlu_pro_w4a.log" || tail -n 5 "$ROOT/mmlu_pro_w4a.log"
  fi
fi
echo "[$(date +%T)] GPU5 CHAIN DONE"
