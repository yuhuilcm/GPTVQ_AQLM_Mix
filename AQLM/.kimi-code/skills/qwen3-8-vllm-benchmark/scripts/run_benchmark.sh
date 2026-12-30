#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AQLM_ROOT="/data/yuhui/soft/AQLM"
LOG_DIR="$AQLM_ROOT/experiments/qwen3_8_medium/logs"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
MODE="${1:-tuned}"
VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$LOG_DIR"
export PATH="/data/miniforge3/envs/yuhui_aqlm/bin:$PATH"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES"

run_eager() {
  cd "$AQLM_ROOT"
  "$PYTHON" "$SCRIPT_DIR/vllm_throughput.py" \
    --output "$LOG_DIR/vllm_throughput.json" \
    > "$LOG_DIR/vllm_throughput.log" 2>&1
}

run_graph() {
  cd "$AQLM_ROOT"
  "$PYTHON" "$SCRIPT_DIR/vllm_throughput.py" \
    --cuda-graph \
    --capture-sizes 1,2,4,8 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 8 \
    --output "$LOG_DIR/vllm_throughput_cudagraph.json" \
    > "$LOG_DIR/vllm_throughput_cudagraph.log" 2>&1
}

run_tuned() {
  cd "$AQLM_ROOT"
  "$PYTHON" "$SCRIPT_DIR/vllm_throughput.py" \
    --cuda-graph \
    --capture-sizes 1,2,4,8,16,32 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 32 \
    --output "$LOG_DIR/vllm_throughput_cudagraph_tuned.json" \
    > "$LOG_DIR/vllm_throughput_cudagraph_tuned.log" 2>&1
}

case "$MODE" in
  eager)
    run_eager
    ;;
  graph)
    run_graph
    ;;
  tuned)
    run_tuned
    ;;
  all)
    run_eager
    run_graph
    run_tuned
    "$PYTHON" "$SCRIPT_DIR/compare_results.py"
    ;;
  compare)
    "$PYTHON" "$SCRIPT_DIR/compare_results.py"
    ;;
  *)
    printf 'Usage: %s {eager|graph|tuned|all|compare}\n' "$0" >&2
    exit 2
    ;;
esac
