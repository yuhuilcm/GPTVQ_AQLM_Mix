#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${DATASET_ROOT:-/data/yuhui/dataset}"
PYTHON="${PYTHON:-/data/miniforge3/envs/yuhui_aqlm/bin/python}"

command -v curl >/dev/null
command -v zstd >/dev/null
[[ -x "$PYTHON" ]]

mkdir -p \
  "$DATASET_ROOT/raw/chinese_c4" \
  "$DATASET_ROOT/raw/english_c4" \
  "$DATASET_ROOT/raw/python_code" \
  "$DATASET_ROOT/raw/math" \
  "$DATASET_ROOT/raw/instruction_zh" \
  "$DATASET_ROOT/logs"

download() {
  local url="$1"
  local path="$2"
  local expected_hash="$3"
  local expected_size="$4"
  local actual_hash actual_size

  if [[ -f "$path" ]]; then
    actual_hash="$(sha256sum "$path" | cut -d ' ' -f 1)"
    actual_size="$(stat -c '%s' "$path")"
    if [[ "$actual_hash" == "$expected_hash" && "$actual_size" == "$expected_size" ]]; then
      printf 'Verified existing file: %s\n' "$path"
      return
    fi
    printf 'Refusing to overwrite unexpected existing file: %s\n' "$path" >&2
    return 1
  fi

  curl --fail --location --silent --show-error \
    --retry 5 --retry-all-errors --connect-timeout 30 \
    --continue-at - \
    --output "$path.part" \
    "$url"

  actual_hash="$(sha256sum "$path.part" | cut -d ' ' -f 1)"
  actual_size="$(stat -c '%s' "$path.part")"
  if [[ "$actual_hash" != "$expected_hash" || "$actual_size" != "$expected_size" ]]; then
    printf 'Downloaded file failed validation: %s.part\n' "$path" >&2
    printf 'Expected size/hash: %s %s\n' "$expected_size" "$expected_hash" >&2
    printf 'Actual size/hash:   %s %s\n' "$actual_size" "$actual_hash" >&2
    return 1
  fi

  mv "$path.part" "$path"
  sha256sum "$path" > "$path.sha256"
  printf 'Downloaded and verified: %s\n' "$path"
}

download \
  'https://www.modelscope.cn/datasets/swift/chinese-c4/resolve/master/data/chinese-c4-0000-of-0096.jsonl.zst' \
  "$DATASET_ROOT/raw/chinese_c4/chinese-c4-0000-of-0096.jsonl.zst" \
  'cb66910197b2b571e3577edfb8a6d14dcb90354da96a4dc1a34d94c4293a5ec9' \
  '238339507'

download \
  'https://www.modelscope.cn/datasets/allenai/c4/resolve/master/en/c4-train.00000-of-01024.json.gz' \
  "$DATASET_ROOT/raw/english_c4/c4-train.00000-of-01024.json.gz" \
  '8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9' \
  '319308785'

download \
  'https://www.modelscope.cn/datasets/bigcode/the-stack-smol/resolve/master/data/python/data.json' \
  "$DATASET_ROOT/raw/python_code/data.json" \
  '9c40af895077d72688e050ef9dac823f729fd7c3bc6240d615e6d88e24054d12' \
  '86969704'

download \
  'https://www.modelscope.cn/datasets/AI-ModelScope/MetaMathQA/resolve/master/default_train.jsonl' \
  "$DATASET_ROOT/raw/math/default_train.jsonl" \
  '134364d59ef5d4a00e1f4269a3e4db0274d0b46e9f932bb6a6ea9b1790f748a5' \
  '235462431'

download \
  'https://www.modelscope.cn/datasets/AI-ModelScope/alpaca-gpt4-data-zh/resolve/master/train.csv' \
  "$DATASET_ROOT/raw/instruction_zh/train.csv" \
  '8383d6dacfd4f03a99b29ecf0e18a21b13fc46e46acf57a7436d1562fb144a0d' \
  '31804437'

printf 'All raw inputs are present and verified under %s/raw\n' "$DATASET_ROOT"
