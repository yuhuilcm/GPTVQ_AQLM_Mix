#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?Usage: run_benchmark.sh MODEL_PATH [MODEL_NAME] [PORT]}"
MODEL_NAME="${2:-$(basename "$MODEL_PATH")}"
PORT="${3:-8322}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhui/workspace/tst_out}"
BENCHMARK_IMAGE="${BENCHMARK_IMAGE:-harbor.xffuture.com/llm-optimize-algo/benchmark:v1.0.1.11}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.20.2}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.ustc.edu.cn/pypi/simple}"
INSTALL_TRANSFORMERS="${INSTALL_TRANSFORMERS:-1}"
NUMREPEATS="${NUMREPEATS:-1}"
MAX_TOKENS="${MAX_TOKENS:-1000}"
CONCURRENCIES="${CONCURRENCIES:-1 4 8}"
LENGTHS="${LENGTHS:-512 1024 2048 4096 8192 20000 40000 60000}"
MODEL_BASENAME="$(basename "$MODEL_PATH")"
CONTAINER_NAME="${CONTAINER_NAME:-benchmark_${MODEL_BASENAME}}"
CONTAINER_NAME="$(printf '%s' "$CONTAINER_NAME" | tr -cs 'A-Za-z0-9_.-' '_')"
OUTPUT_HOST_DIR="$OUTPUT_ROOT/tst_out_$MODEL_BASENAME"

[[ -d "$MODEL_PATH" ]]
mkdir -p "$OUTPUT_HOST_DIR"

on_exit() {
  local status="$?"
  if [[ "$status" -ne 0 ]]; then
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
}
trap on_exit EXIT

command=(
  docker run --rm
  --network=host
  --name "$CONTAINER_NAME"
  -e UNSET_PROXY=1
  -e TOKENZIER_DIR=/workspace/token_dir
  -e OUTPUT_DIR=/workspace/out_dir
  -e "BASE_URL=http://127.0.0.1:$PORT/v1"
  -e "MODEL_NAME=$MODEL_NAME"
  -e "NUMREPEATS=$NUMREPEATS"
  -e "MAX_TOKENS=$MAX_TOKENS"
  -e "CONCURRENCIES=$CONCURRENCIES"
  -e "LENGTHS=$LENGTHS"
  -v "$MODEL_PATH:/workspace/token_dir"
  -v "$OUTPUT_HOST_DIR:/workspace/out_dir"
  "$BENCHMARK_IMAGE"
)

if [[ "$INSTALL_TRANSFORMERS" == "1" ]]; then
  command+=(bash -c "python -m pip install --no-cache-dir --index-url $PIP_INDEX_URL transformers==$TRANSFORMERS_VERSION && bash run_all_exp.sh")
else
  command+=(bash run_all_exp.sh)
fi

printf 'Benchmark model: %s\nService: http://127.0.0.1:%s/v1\nOutput: %s\nContainer: %s\n' \
  "$MODEL_NAME" "$PORT" "$OUTPUT_HOST_DIR" "$CONTAINER_NAME"
"${command[@]}"
