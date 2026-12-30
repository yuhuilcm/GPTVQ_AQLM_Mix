#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${DATASET_ROOT:-/data/yuhui/dataset}"
PYTHON="${PYTHON:-/data/miniforge3/envs/yuhui_aqlm/bin/python}"
CALIBRATION_DIR="$DATASET_ROOT/calibration"
CALIBRATION="$CALIBRATION_DIR/qwen3_8_n128_s2048.pt"
METADATA="$CALIBRATION_DIR/qwen3_8_n128_s2048_metadata.json"
VALIDATION="$CALIBRATION_DIR/qwen3_8_n128_s2048_validation.json"

if [[ -f "$CALIBRATION" && -f "$METADATA" && -f "$VALIDATION" ]]; then
  "$PYTHON" "$SCRIPT_DIR/verify_calibration.py"
  (
    cd "$DATASET_ROOT"
    sha256sum \
      calibration/qwen3_8_n128_s2048.pt \
      calibration/qwen3_8_n128_s2048_metadata.json \
      calibration/qwen3_8_n128_s2048_validation.json \
      > calibration/SHA256SUMS
  )
  printf 'Verified existing calibration data; preparation skipped.\n'
  exit 0
fi

bash "$SCRIPT_DIR/download_data.sh"
mkdir -p "$CALIBRATION_DIR" "$DATASET_ROOT/logs"

PYTHONUNBUFFERED=1 "$PYTHON" "$SCRIPT_DIR/prepare_calibration.py" \
  --dataset-root "$DATASET_ROOT" \
  --model-path /data/models/Qwen3.8-27B \
  --output-dir "$CALIBRATION_DIR" \
  --seed 0 \
  > "$DATASET_ROOT/logs/prepare_calibration.log" 2>&1

(
  cd "$DATASET_ROOT"
  sha256sum \
    calibration/qwen3_8_n128_s2048.pt \
    calibration/qwen3_8_n128_s2048_metadata.json \
    calibration/qwen3_8_n128_s2048_validation.json \
    > calibration/SHA256SUMS
)

"$PYTHON" "$SCRIPT_DIR/verify_calibration.py"
printf 'Calibration data preparation completed.\n'
