#!/usr/bin/env bash
set -euo pipefail

AQLM_ROOT="/data/yuhui/soft/AQLM"
MODEL_PATH="/data/models/Qwen3.8-27B"
CALIBRATION="/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
OUTPUT_ROOT="$AQLM_ROOT/experiments/qwen3_8_3bit"
QUANT_DIR="$OUTPUT_ROOT/quant_output"
HF_STAGING="$OUTPUT_ROOT/hf_output"
FINAL_MODEL="/data/models/Qwen3.8-27B-Quant_AQLM-3bit"
LOG_DIR="$OUTPUT_ROOT/logs"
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

source = Path('$AQLM_ROOT/main.py').read_text(encoding='utf-8')
assert 'train_data = [data[i : i + 1] for i in train_ids]' in source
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
      --num_codebooks=3 \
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
      --expected-codebooks 3 \
      --expected-nsamples 256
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

run_layer0() {
  if [[ -f "$QUANT_DIR/0.pth" ]]; then
    verify_layers 1
    printf 'Valid 3-bit layer 0 already exists; skipping quantization.\n'
    return
  fi
  run_quant "$LOG_DIR/layer0_quant.log" --max_layers=1
  verify_layers 1
  printf '3-bit layer 0 completed. Log: %s\n' "$LOG_DIR/layer0_quant.log"
}

run_full() {
  if full_is_complete; then
    verify_layers 64
    printf 'Valid full 3-bit checkpoint already exists; skipping quantization.\n'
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
  printf 'Full 64-layer 3-bit quantization completed. Log: %s\n' "$full_log"
}

verify_hf_model() {
  "$PYTHON" - <<PY
import json
from pathlib import Path
path = Path('$FINAL_MODEL')
config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
assert config['text_config']['num_hidden_layers'] == 64
assert len(config['text_config']['layer_types']) == 64
quant = config['quantization_config']
assert quant['quant_method'] == 'aqlm'
assert quant['num_codebooks'] == 3
assert quant['nbits_per_codebook'] == 8
assert quant['in_group_size'] == 8
assert (path / 'model.safetensors').is_file()
assert (path / 'tokenizer.json').is_file()
print('Verified HF model:', path)
print('HF quantization: AQLM 3x8, group size 8, 64 layers')
PY
}

export_model() {
  if [[ -d "$FINAL_MODEL" ]]; then
    verify_hf_model
    printf 'Valid final 3-bit model already exists; skipping export.\n'
    return
  fi
  verify_layers 64
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 \
      "$PYTHON" convert_to_hf.py "$MODEL_PATH" "$QUANT_DIR" "$HF_STAGING" \
      --save_safetensors --save_tokenizer \
      > "$LOG_DIR/export_hf.log" 2>&1
  )
  mv "$HF_STAGING" "$FINAL_MODEL"
  verify_hf_model
  printf 'Exported 3-bit model to %s\n' "$FINAL_MODEL"
}

verify_bf16_model() {
  local path="${1:-$FINAL_MODEL}"
  "$PYTHON" - "$path" <<'PY'
import json
import sys
from pathlib import Path
from safetensors import safe_open

path = Path(sys.argv[1])
config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
assert config['dtype'] == 'bfloat16'
assert config.get('torch_dtype', 'bfloat16') == 'bfloat16'
assert config['text_config']['dtype'] == 'bfloat16'
generation = json.loads((path / 'generation_config.json').read_text(encoding='utf-8'))
assert generation['do_sample'] is True
assert generation['temperature'] == 1.0
assert generation['top_k'] == 20
assert generation['top_p'] == 0.95
assert generation['eos_token_id'] == [248046, 248044]
with safe_open(path / 'model.safetensors', framework='pt', device='cpu') as weights:
    prefix = 'model.language_model.layers.0.linear_attn'
    assert weights.get_slice(f'{prefix}.A_log').get_dtype() == 'BF16'
    assert weights.get_slice('lm_head.weight').get_dtype() == 'BF16'
    assert weights.get_slice(f'{prefix}.in_proj_qkv.codebooks').get_dtype() == 'F16'
    assert weights.get_slice(f'{prefix}.in_proj_qkv.codes').get_dtype() == 'I8'
print('Verified BF16 weights and aligned generation config:', path)
PY
}

export_bf16_model() {
  if verify_bf16_model "$FINAL_MODEL" >/dev/null 2>&1; then
    printf 'Valid BF16 3-bit model already exists; skipping export.\n'
    return
  fi
  local staging="$OUTPUT_ROOT/hf_output_bf16"
  local backup="/data/models/Qwen3.8-27B-Quant_AQLM-3bit-fp16-backup"
  [[ ! -e "$backup" ]] || { printf 'Backup path already exists: %s\n' "$backup" >&2; return 1; }
  verify_layers 64
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 \
      "$PYTHON" convert_to_hf.py "$MODEL_PATH" "$QUANT_DIR" "$staging" \
      --save_safetensors --save_tokenizer --save_dtype bfloat16 \
      > "$LOG_DIR/export_bf16.log" 2>&1
  )
  verify_bf16_model "$staging"
  mv "$FINAL_MODEL" "$backup"
  mv "$staging" "$FINAL_MODEL"
  verify_bf16_model "$FINAL_MODEL"
  verify_hf_model
  printf 'Exported BF16 3-bit model to %s; FP16 backup: %s\n' "$FINAL_MODEL" "$backup"
}

case "$STAGE" in
  layer0)
    run_layer0
    ;;
  full|resume)
    run_full
    ;;
  export)
    export_model
    ;;
  export_bf16)
    export_bf16_model
    ;;
  all)
    run_layer0
    run_full
    export_model
    ;;
  verify)
    verify_layers "${2:-64}"
    if [[ -d "$FINAL_MODEL" ]]; then
      verify_hf_model
    fi
    ;;
  verify_bf16)
    verify_layers "${2:-64}"
    verify_bf16_model "$FINAL_MODEL"
    verify_hf_model
    ;;
  *)
    printf 'Usage: %s {layer0|full|resume|export|export_bf16|all|verify [1|64]|verify_bf16 [1|64]}\n' "$0" >&2
    exit 2
    ;;
esac
