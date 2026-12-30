#!/usr/bin/env bash
# Single-variable experiment: wikitext2 calibration vs agent_cal_segments calibration.
# All quantization hyperparameters match experiments/qwen3_8_3bit_scale4/param_ab/beam4
# (the run that produced Qwen3.8-27B-Quant_AQLM-3bit-scale4-beam4-packed):
#   3x8 codebooks, scale_nbits=4, beam_size=4, nsamples=256, val_size=16, seed=0.
# Only the calibration source changes: agent_cal_segments.pt -> wikitext2 train 256x2048.
# PPL evaluation uses /data/yuhui/soft/ppl_eval_package (145x2048 non-overlap, wiki-2-raw-v1).
set -euo pipefail

AQLM_ROOT="/data/yuhui/soft/AQLM"
MODEL_PATH="/data/models/Qwen3.8-27B"
CALIBRATION="/data/yuhui/dataset/calibration/qwen3_8_wikitext2_n256_s2048.pt"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
OUTPUT_ROOT="$AQLM_ROOT/experiments/qwen3_8_3bit_wikicalib"
QUANT_DIR="$OUTPUT_ROOT/quant_output"
FINAL_MODEL="/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-beam4-wikicalib"
LOG_DIR="$OUTPUT_ROOT/logs"
VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3,4,5,6}"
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
import hashlib, json
from pathlib import Path
import torch

path = Path('$CALIBRATION')
data = torch.load(path, map_location='cpu', weights_only=True)
assert data.shape == (256, 2048)
assert data.dtype == torch.int64
expected = json.loads(path.with_suffix('.metadata.json').read_text())['sha256']
assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
print('Wiki calibration verified:', path, 'sha256=', expected[:16])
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
      --scale_nbits=4 \
      --beam_size=4 \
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
assert args.get('beam_size') == 4
assert args.get('scale_nbits') == 4
raise SystemExit(0 if args.get('max_layers') is None else 1)
PY
}

run_layer0() {
  if [[ -f "$QUANT_DIR/0.pth" ]]; then
    verify_layers 1
    printf 'Valid wikicalib layer 0 already exists; skipping quantization.\n'
    return
  fi
  run_quant "$LOG_DIR/layer0_quant.log" --max_layers=1
  verify_layers 1
  printf 'Wiki-calib layer 0 completed. Log: %s\n' "$LOG_DIR/layer0_quant.log"
}

run_full() {
  if full_is_complete; then
    verify_layers 64
    printf 'Valid full wikicalib checkpoint already exists; skipping quantization.\n'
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
  printf 'Full 64-layer wikicalib quantization completed. Log: %s\n' "$full_log"
}

verify_dense_model() {
  "$PYTHON" - <<PY
import json
from pathlib import Path
from safetensors import safe_open

path = Path('$FINAL_MODEL')
config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
assert config['dtype'] == 'bfloat16'
assert config['text_config']['num_hidden_layers'] == 64
assert 'quantization_config' not in config
files = sorted(path.glob('model-*.safetensors'))
assert files, 'no dense shards found'
with safe_open(files[0], framework='pt', device='cpu') as weights:
    keys = list(weights.keys())
    assert not any(k.endswith(('.codebooks', '.codes')) for k in keys)
print('Verified dense BF16 model:', path)
PY
}

export_dense() {
  if verify_dense_model >/dev/null 2>&1; then
    printf 'Valid dense wikicalib model already exists; skipping export.\n'
    return
  fi
  full_is_complete
  verify_layers 64
  local staging="$OUTPUT_ROOT/hf_output_bf16"
  (
    cd "$AQLM_ROOT"
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 \
      "$PYTHON" export_qwen3_8_dense.py "$MODEL_PATH" "$QUANT_DIR" "$staging" \
      > "$LOG_DIR/export_bf16.log" 2>&1
  )
  mv "$staging" "$FINAL_MODEL"
  verify_dense_model
  printf 'Exported dense BF16 wikicalib model to %s\n' "$FINAL_MODEL"
}

run_aligned_ppl() {
  local ppl_dir="/data/yuhui/soft/ppl_eval_package/code"
  (
    cd "$ppl_dir"
    CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
    PYTHONPATH="$ppl_dir" \
      "$PYTHON" qwen.py "$FINAL_MODEL" wikitext2 --no-quant --wbits 16 \
      --parallel "${#VISIBLE_DEVICE_ARRAY[@]}" \
      > "$LOG_DIR/aligned_ppl.log" 2>&1
  )
  printf 'Aligned PPL log: %s\n' "$LOG_DIR/aligned_ppl.log"
}

case "$STAGE" in
  layer0) run_layer0 ;;
  full|resume) run_full ;;
  export) export_dense ;;
  ppl) run_aligned_ppl ;;
  all) run_layer0; run_full; export_dense; run_aligned_ppl ;;
  verify) verify_layers "${2:-64}" ;;
  *) printf 'Usage: %s {layer0|full|resume|export|ppl|all|verify [1|64]}\n' "$0" >&2; exit 2 ;;
esac
