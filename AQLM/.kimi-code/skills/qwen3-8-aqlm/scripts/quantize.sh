#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AQLM_ROOT="/data/yuhui/soft/AQLM"
MODEL_PATH="/data/models/Qwen3.8-27B"
CALIBRATION="/data/yuhui/dataset/calibration/qwen3_8_n128_s2048.pt"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
OUTPUT_ROOT="$AQLM_ROOT/experiments/qwen3_8_medium"
QUANT_DIR="$OUTPUT_ROOT/medium_quant_output"
LOG_DIR="$OUTPUT_ROOT/logs"
VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
STAGE="${1:-all}"

[[ -x "$PYTHON" ]]
[[ -d "$AQLM_ROOT" ]]
[[ -d "$MODEL_PATH" ]]
mkdir -p "$QUANT_DIR" "$LOG_DIR"

check_main_tensor_split() {
  "$PYTHON" - <<'PY'
from pathlib import Path
source = Path('/data/yuhui/soft/AQLM/main.py').read_text(encoding='utf-8')
required = 'train_data = [data[i : i + 1] for i in train_ids]'
if required not in source:
    raise SystemExit(
        'main.py lacks the Tensor validation-split fix. '
        'Apply the exact fix documented in SKILL.md before quantizing.'
    )
PY
}

run_quant() {
  local log_path="$1"
  shift
  check_main_tensor_split
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PYTHON" main.py "$MODEL_PATH" "$CALIBRATION" \
      --nsamples=128 \
      --val_size=16 \
      --model_seqlen=2048 \
      --num_codebooks=2 \
      --nbits_per_codebook=8 \
      --in_group_size=8 \
      --out_group_size=1 \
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
      --devices cuda:0 cuda:1 cuda:2 cuda:3 \
      "$@" \
      > "$log_path" 2>&1
  )
}

verify_layers() {
  (
    cd "$AQLM_ROOT"
    "$PYTHON" "$SCRIPT_DIR/verify_checkpoint.py" "$QUANT_DIR" --expected-layers "$1"
  )
}

full_is_complete() {
  [[ -f "$QUANT_DIR/63.pth" && -f "$QUANT_DIR/args.pt" ]] || return 1
  "$PYTHON" - <<PY
import torch
args = torch.load('$QUANT_DIR/args.pt', map_location='cpu', weights_only=False)
raise SystemExit(0 if args.get('max_layers') is None else 1)
PY
}

case "$STAGE" in
  download)
    bash "$SCRIPT_DIR/download_data.sh"
    ;;
  prepare)
    bash "$SCRIPT_DIR/prepare_data.sh"
    ;;
  layer0)
    bash "$SCRIPT_DIR/prepare_data.sh"
    if [[ -f "$QUANT_DIR/0.pth" ]]; then
      verify_layers 1
      printf 'Layer 0 already exists and is valid; quantization skipped.\n'
    else
      run_quant "$LOG_DIR/layer0_quant.log" --max_layers=1
      verify_layers 1
      printf 'Layer 0 quantization completed. Log: %s\n' "$LOG_DIR/layer0_quant.log"
    fi
    ;;
  full|all|resume)
    bash "$SCRIPT_DIR/prepare_data.sh"
    if full_is_complete; then
      verify_layers 64
      printf 'Full 64-layer checkpoint already exists and is valid; quantization skipped.\n'
      exit 0
    fi
    if [[ ! -f "$QUANT_DIR/0.pth" ]]; then
      run_quant "$LOG_DIR/layer0_quant.log" --max_layers=1
      verify_layers 1
    fi
    run_quant "$LOG_DIR/full_quant.log"
    verify_layers 64
    printf 'Full 64-layer quantization completed. Log: %s\n' "$LOG_DIR/full_quant.log"
    ;;
  verify)
    "$PYTHON" "$SCRIPT_DIR/verify_calibration.py"
    verify_layers "${2:-64}"
    ;;
  *)
    printf 'Usage: %s {download|prepare|layer0|full|all|resume|verify [1|64]}\n' "$0" >&2
    exit 2
    ;;
esac
