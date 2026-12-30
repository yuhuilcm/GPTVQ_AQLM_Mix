#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="benchmark_qwen38_aqlm4bit"
OUTPUT_HOST_DIR="/data/yuhui/workspace/tst_out/tst_out_qwen38_aqlm4bit"
MODEL_DIR="/data/models/Qwen3.8-27B-Quant_AQLM-4bit"

mkdir -p "$OUTPUT_HOST_DIR"

cleanup_failed_container() {
  local status="$1"
  if [[ "$status" -ne 0 ]]; then
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  exit "$status"
}
trap 'cleanup_failed_container $?' EXIT

docker run --rm \
  --network=host \
  --name "$CONTAINER_NAME" \
  -e UNSET_PROXY=1 \
  -e TOKENZIER_DIR=/workspace/token_dir \
  -e OUTPUT_DIR=/workspace/out_dir \
  -e BASE_URL=http://127.0.0.1:8322/v1 \
  -e MODEL_NAME=Qwen3.8-27B-Quant_AQLM-4bit \
  -e NUMREPEATS=1 \
  -e MAX_TOKENS=1000 \
  -e CONCURRENCIES="1 4 8" \
  -e LENGTHS="512 1024 2048 4096 8192 20000 40000 60000" \
  -v "$MODEL_DIR":/workspace/token_dir \
  -v "$OUTPUT_HOST_DIR":/workspace/out_dir \
  harbor.xffuture.com/llm-optimize-algo/benchmark:v1.0.1.11 \
  bash -c 'python -m pip install --no-cache-dir --index-url https://mirrors.ustc.edu.cn/pypi/simple transformers==5.20.2 && bash run_all_exp.sh'
