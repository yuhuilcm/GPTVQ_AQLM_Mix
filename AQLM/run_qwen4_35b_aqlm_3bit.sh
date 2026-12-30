#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B (qwen4_moe) 3bit AQLM 量化脚本
# 默认只在物理 6 号卡、conda 环境 yuhui_aqlm 下运行（单卡 --devices cuda:0）。
# 用法:
#   bash run_qwen4_35b_aqlm_3bit.sh prepare_calib
#   bash run_qwen4_35b_aqlm_3bit.sh smoke
#   bash run_qwen4_35b_aqlm_3bit.sh layer0
#   bash run_qwen4_35b_aqlm_3bit.sh full      # 或 resume
#   bash run_qwen4_35b_aqlm_3bit.sh export_dense [QUANT_DIR] [OUT_DIR]

AQLM_ROOT="/data/yuhui/soft/AQLM"
MODEL_PATH="${MODEL_PATH:-/data/models/Qwen4-35B-A3B}"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
CALIBRATION="${CALIBRATION:-/data/yuhui/dataset/calibration/qwen4_wikitext2_n256_s2048.pt}"

VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
STAGE="${1:-smoke}"

NUM_CODEBOOKS="${NUM_CODEBOOKS:-3}"
NBITS_PER_CODEBOOK="${NBITS_PER_CODEBOOK:-8}"
IN_GROUP_SIZE="${IN_GROUP_SIZE:-8}"
OUT_GROUP_SIZE="${OUT_GROUP_SIZE:-1}"
SCALE_NBITS="${SCALE_NBITS:-0}"
BEAM_SIZE="${BEAM_SIZE:-4}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-5}"
NSAMPLES="${NSAMPLES:-256}"
VAL_SIZE="${VAL_SIZE:-16}"
MODEL_SEQLEN="${MODEL_SEQLEN:-2048}"
FINETUNE_MAX_EPOCHS="${FINETUNE_MAX_EPOCHS:-0}"
TRUE_SEQUENTIAL="${TRUE_SEQUENTIAL:-0}"
QWEN4_MOE_EXPERT_GROUP_SIZE="${QWEN4_MOE_EXPERT_GROUP_SIZE:-64}"

if [[ "$STAGE" == "smoke" ]]; then
  OUTPUT_ROOT="${OUTPUT_ROOT:-$AQLM_ROOT/experiments/qwen4_35b_3bit_smoke}"
  QUANT_DIR="$OUTPUT_ROOT/quant_output"
  FINAL_MODEL="${FINAL_MODEL:-/data/models/Qwen4-35B-A3B-Quant_AQLM-3bit-smoke-dense-bf16}"
  LOG_DIR="$OUTPUT_ROOT/logs"
  mkdir -p "$QUANT_DIR" "$LOG_DIR"
else
  OUTPUT_ROOT="${OUTPUT_ROOT:-$AQLM_ROOT/experiments/qwen4_35b_aqlm_3bit}"
  QUANT_DIR="${QUANT_DIR:-$OUTPUT_ROOT/quant_output}"
  FINAL_MODEL="${FINAL_MODEL:-/data/models/Qwen4-35B-A3B-Quant_AQLM-3bit-dense-bf16}"
  LOG_DIR="$OUTPUT_ROOT/logs"
  mkdir -p "$QUANT_DIR" "$LOG_DIR"
fi

# Only pass cuda:0 because CUDA_VISIBLE_DEVICES restricts visibility to GPU 6.
DEVICE_ARGS=("cuda:0")

run_quant() {
  local log_path="$1"
  shift
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "$PYTHON" main.py "$MODEL_PATH" "$CALIBRATION" \
      --nsamples="$NSAMPLES" \
      --val_size="$VAL_SIZE" \
      --model_seqlen="$MODEL_SEQLEN" \
      --num_codebooks="$NUM_CODEBOOKS" \
      --nbits_per_codebook="$NBITS_PER_CODEBOOK" \
      --in_group_size="$IN_GROUP_SIZE" \
      --out_group_size="$OUT_GROUP_SIZE" \
      --scale_nbits="$SCALE_NBITS" \
      --beam_size="$BEAM_SIZE" \
      --init_max_iter=10 \
      --init_max_points_per_centroid=64 \
      --init_block_size_vals=67108864 \
      --steps_per_epoch="$STEPS_PER_EPOCH" \
      --max_epochs="$MAX_EPOCHS" \
      --relative_mse_tolerance=0.01 \
      --finetune_max_epochs="$FINETUNE_MAX_EPOCHS" \
      --finetune_batch_size=8 \
      --local_batch_size=1 \
      --offload_activations \
      --save="$QUANT_DIR" \
      --resume \
      --skip_eval \
      --attn_implementation=eager \
      --qwen4_moe_expert_group_size="$QWEN4_MOE_EXPERT_GROUP_SIZE" \
      --devices "${DEVICE_ARGS[@]}" \
      "$@" \
      > "$log_path" 2>&1
  )
}

prepare_calib() {
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
      "$PYTHON" prepare_qwen4_calibration.py \
        --model-path "$MODEL_PATH" \
        --output "$CALIBRATION" \
        --n 256 --seqlen 2048
  )
}

[[ -x "$PYTHON" ]]

case "$STAGE" in
  prepare_calib)
    prepare_calib
    ;;
  smoke)
    if [[ ! -f "$CALIBRATION" ]]; then prepare_calib; fi
    run_quant "$LOG_DIR/smoke_quant.log" \
      --max_layers=1 --qwen4_moe_debug_experts="${DEBUG_EXPERTS:-8}"
    SMOKE_LAYERS=1 "$PYTHON" "$AQLM_ROOT/verify_qwen4_moe_aqlm.py" "$QUANT_DIR" \
      --expected-layers 1 --expected-codebooks "$NUM_CODEBOOKS" \
      $( [[ "$SCALE_NBITS" != "0" ]] && printf -- '--expected-scale-nbits %s' "$SCALE_NBITS" )
    printf 'Smoke quant finished. Log: %s\n' "$LOG_DIR/smoke_quant.log"
    ;;
  smoke_export)
    SRC_QDIR="${2:-$AQLM_ROOT/experiments/qwen4_35b_3bit_smoke/quant_output}"
    DST_DIR="${3:-$AQLM_ROOT/experiments/qwen4_35b_3bit_smoke/dense_bf16}"
    "$PYTHON" "$AQLM_ROOT/export_qwen4_moe_dense.py" "$MODEL_PATH" "$SRC_QDIR" "$DST_DIR"
    ;;
  layer0)
    if [[ ! -f "$CALIBRATION" ]]; then prepare_calib; fi
    if [[ ! -f "$QUANT_DIR/0.pth" ]]; then
      run_quant "$LOG_DIR/layer0_quant.log" --max_layers=1
    fi
    "$PYTHON" "$AQLM_ROOT/verify_qwen4_moe_aqlm.py" "$QUANT_DIR" \
      --expected-layers 1 --expected-codebooks "$NUM_CODEBOOKS" \
      $( [[ "$SCALE_NBITS" != "0" ]] && printf -- '--expected-scale-nbits %s' "$SCALE_NBITS" )
    ;;
  full|resume)
    if [[ ! -f "$CALIBRATION" ]]; then prepare_calib; fi
    SEQ_ARGS=()
    if [[ "$TRUE_SEQUENTIAL" == "1" ]]; then SEQ_ARGS+=(--true-sequential); fi
    run_quant "$LOG_DIR/full_quant.log" "${SEQ_ARGS[@]}" "$@"
    "$PYTHON" "$AQLM_ROOT/verify_qwen4_moe_aqlm.py" "$QUANT_DIR" \
      --expected-layers 40 --expected-codebooks "$NUM_CODEBOOKS" \
      $( [[ "$SCALE_NBITS" != "0" ]] && printf -- '--expected-scale-nbits %s' "$SCALE_NBITS" )
    ;;
  export_dense)
    SRC_QDIR="${2:-$QUANT_DIR}"
    DST_DIR="${3:-$FINAL_MODEL}"
    "$PYTHON" "$AQLM_ROOT/export_qwen4_moe_dense.py" "$MODEL_PATH" "$SRC_QDIR" "$DST_DIR"
    ;;
  verify)
    "$PYTHON" "$AQLM_ROOT/verify_qwen4_moe_aqlm.py" "$QUANT_DIR" \
      --expected-layers "${EXPECTED_LAYERS:-40}" --expected-codebooks "$NUM_CODEBOOKS"
    ;;
  *)
    printf 'Usage: %s {prepare_calib|smoke|smoke_export|layer0|full|resume|export_dense [QUANT_DIR] [OUT_DIR]|verify}\n' "$0" >&2
    exit 2
    ;;
esac
