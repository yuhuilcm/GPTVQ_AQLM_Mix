#!/usr/bin/env bash
# AQLM 2bit (num_codebooks=2, nbits_per_codebook=8) + scale_nbits=4 全量量化与评测。
# 与 3bit scale4 实验同校准数据/优化参数, 仅码本数 3->2;
# 有效位宽 ~2bit codes + 0.5bit scale 索引 = ~2.5 bit/weight。
# BEAM_SIZE: 默认 4 (beam4 全量 40/41 层 out_val_loss 优于 beam1 -4.1%);
# 决策规则: 若 beam4 packed robot_lab 明显低于 0.6250 基线, 启动时改 BEAM_SIZE=1。
# 用法: bash run_qwen3_8_aqlm_2bit_scale4.sh {layer0|full|resume|export_packed|eval|all|verify [1|64]}
set -euo pipefail

BEAM_SIZE="${BEAM_SIZE:-4}"

AQLM_ROOT="/data/yuhui/soft/AQLM"
MODEL_PATH="/data/models/Qwen3.8-27B"
CALIBRATION="/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
OUTPUT_ROOT="$AQLM_ROOT/experiments/qwen3_8_2bit_scale4"
QUANT_DIR="$OUTPUT_ROOT/quant_output"
PACKED_MODEL="/data/models/Qwen3.8-27B-Quant_AQLM-2bit-scale4-packed"
LOG_DIR="$OUTPUT_ROOT/logs"
EVAL_NAME="aqlm2_scale4_packed"
KIT_ROOT="/data/yuhui/dataset/agent_cal/tau2-robot-testkit"
VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"
STAGE="${1:-all}"

[[ -x "$PYTHON" ]]
[[ -f "$CALIBRATION" ]]
mkdir -p "$QUANT_DIR" "$LOG_DIR"
IFS=',' read -r -a VISIBLE_DEVICE_ARRAY <<< "$VISIBLE_DEVICES"
DEVICE_ARGS=()
for index in "${!VISIBLE_DEVICE_ARRAY[@]}"; do
  DEVICE_ARGS+=("cuda:$index")
done

check_setup() {
  "$PYTHON" - <<PY
import hashlib
from pathlib import Path
import torch

path = Path('$CALIBRATION')
data = torch.load(path, map_location='cpu', weights_only=True)
assert data.shape == (300, 2048)
assert data.dtype == torch.int64
assert hashlib.sha256(path.read_bytes()).hexdigest() == 'ba72c8049bdbdcbcfe85acbfd1ca60eb681c8b2f8b89df35937f1e314b823d5a'
print('Calibration and Tensor validation split verified')
PY
}

run_quant() {
  local log_path="$1"
  shift
  check_setup
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PYTHON" main.py "$MODEL_PATH" "$CALIBRATION" \
      --nsamples=256 \
      --val_size=16 \
      --model_seqlen=2048 \
      --num_codebooks=2 \
      --nbits_per_codebook=8 \
      --in_group_size=8 \
      --out_group_size=1 \
      --scale_nbits=4 \
      --beam_size="$BEAM_SIZE" \
      --init_max_iter=10 \
      --init_max_points_per_centroid=64 \
      --init_block_size_vals=67108864 \
      --steps_per_epoch=5 \
      --max_epochs=10 \
      --relative_mse_tolerance=0.01 \
      --finetune_max_epochs=3 \
      --finetune_early_stop=2 \
      --finetune_batch_size=8 \
      --local_batch_size=1 \
      --finetune_keep_best \
      --true-sequential \
      --offload_activations \
      --save="$QUANT_DIR" \
      --resume \
      --skip_eval \
      --attn_implementation=eager \
      --devices "${DEVICE_ARGS[@]}" \
      "$@" \
      > "$log_path" 2>&1
  )
}

verify_layers() {
  (
    cd "$AQLM_ROOT"
    "$PYTHON" verify_qwen3_8_aqlm.py "$QUANT_DIR" \
      --expected-layers "$1" \
      --expected-codebooks 2 \
      --expected-nsamples 256 \
      --expected-scale-nbits 4
  )
}

full_is_complete() {
  [[ -f "$QUANT_DIR/63.pth" && -f "$QUANT_DIR/args.pt" ]] || return 1
  "$PYTHON" - <<PY
import torch
args = torch.load('$QUANT_DIR/args.pt', map_location='cpu', weights_only=False)
raise SystemExit(0 if args.get('max_layers') is None and args.get('scale_nbits') == 4 else 1)
PY
}

run_layer0() {
  if [[ -f "$QUANT_DIR/0.pth" ]]; then
    verify_layers 1
    printf 'Valid 2bit-scale4 layer 0 already exists; skipping quantization.\n'
    return
  fi
  run_quant "$LOG_DIR/layer0_quant.log" --max_layers=1
  verify_layers 1
  printf '2bit-scale4 layer 0 completed. Log: %s\n' "$LOG_DIR/layer0_quant.log"
}

run_full() {
  if full_is_complete; then
    verify_layers 64
    printf 'Valid full 2bit-scale4 checkpoint already exists; skipping quantization.\n'
    return
  fi
  if [[ ! -f "$QUANT_DIR/0.pth" ]]; then
    run_layer0
  fi
  local full_log="$LOG_DIR/full_quant.log"
  if [[ "$STAGE" == "resume" ]]; then
    full_log="$LOG_DIR/resume_quant.log"
  fi
  run_quant "$full_log"
  verify_layers 64
  printf 'Full 64-layer 2bit-scale4 quantization completed. Log: %s\n' "$full_log"
}

export_packed() {
  if [[ -f "$PACKED_MODEL/model.safetensors" ]]; then
    printf 'Packed model already exists: %s\n' "$PACKED_MODEL"
    return
  fi
  verify_layers 64
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 \
      "$PYTHON" export_qwen3_8_packed.py "$MODEL_PATH" "$QUANT_DIR" "$PACKED_MODEL" \
      > "$LOG_DIR/export_packed.log" 2>&1
  )
  printf 'Exported packed 2bit-scale4 model to %s\n' "$PACKED_MODEL"
}

run_eval() {
  [[ -f "$PACKED_MODEL/model.safetensors" ]] || { printf 'Packed model missing\n' >&2; return 1; }
  mkdir -p "$OUTPUT_ROOT/evaluation/$EVAL_NAME"
  KIT_ROOT="$KIT_ROOT" \
  RUN_DIR="$OUTPUT_ROOT/evaluation/$EVAL_NAME" \
  STOP_SERVICE_AFTER_EVAL=1 \
  GPU_MEMORY_UTILIZATION=0.95 \
  MAX_NUM_BATCHED_TOKENS=8192 \
    bash "$AQLM_ROOT/run_robotlab_eval.sh" \
      "$PACKED_MODEL" Qwen3.8-27B-AQLM-2bit-scale4-packed 8324 4,5 "$EVAL_NAME" bfloat16
  "$PYTHON" "$KIT_ROOT/results/extract_score.py" \
    "$KIT_ROOT/tau2-bench/data/simulations/$EVAL_NAME" \
    > "$OUTPUT_ROOT/evaluation/$EVAL_NAME/score.txt"
  cat "$OUTPUT_ROOT/evaluation/$EVAL_NAME/score.txt"
}

case "$STAGE" in
  layer0)
    run_layer0
    ;;
  full|resume)
    run_full
    ;;
  export_packed)
    export_packed
    ;;
  eval)
    run_eval
    ;;
  all)
    run_layer0
    run_full
    export_packed
    run_eval
    ;;
  verify)
    verify_layers "${2:-64}"
    ;;
  *)
    printf 'Usage: %s {layer0|full|resume|export_packed|eval|all|verify [1|64]}\n' "$0" >&2
    exit 2
    ;;
esac
