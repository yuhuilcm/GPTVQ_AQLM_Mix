#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?Usage: run_service.sh MODEL_PATH [GPU_IDS] [MODEL_NAME] [PORT]}"
GPU_IDS="${2:-0}"
MODEL_NAME="${3:-$(basename "$MODEL_PATH")}"
PORT="${4:-8322}"
CONDA_ENV="${CONDA_ENV:-yuhui_aqlm}"
PYTHON="${PYTHON:-/data/miniforge3/envs/$CONDA_ENV/bin/python}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
DTYPE="${DTYPE:-float16}"
CAPTURE_SIZES="${CAPTURE_SIZES:-1,2,4,8}"
ENABLE_CUDA_GRAPH="${ENABLE_CUDA_GRAPH:-1}"
ENABLE_TOOLS="${ENABLE_TOOLS:-0}"

[[ -d "$MODEL_PATH" ]]
[[ -x "$PYTHON" ]]
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
TP_SIZE="${TP_SIZE:-${#GPU_ARRAY[@]}}"

args=(
  -m vllm.entrypoints.openai.api_server
  --model "$MODEL_PATH"
  --served-model-name "$MODEL_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --dtype "$DTYPE"
  --tensor-parallel-size "$TP_SIZE"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --language-model-only
  --trust-remote-code
)

if [[ "$ENABLE_CUDA_GRAPH" == "1" ]]; then
  args+=(--compilation-config "{\"cudagraph_capture_sizes\":[${CAPTURE_SIZES}]}")
else
  args+=(--enforce-eager)
fi

if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
  args+=(--speculative-config "$SPECULATIVE_CONFIG")
elif [[ -n "${SPECULATIVE_METHOD:-}" ]]; then
  if [[ "$SPECULATIVE_METHOD" != "mtp" && -z "${DRAFT_MODEL:-}" ]]; then
    printf 'DRAFT_MODEL is required for %s\n' "$SPECULATIVE_METHOD" >&2
    exit 2
  fi
  if [[ -z "${NUM_SPECULATIVE_TOKENS:-}" ]]; then
    printf 'NUM_SPECULATIVE_TOKENS is required for %s\n' "$SPECULATIVE_METHOD" >&2
    exit 2
  fi
  SPECULATIVE_CONFIG="{\"method\":\"$SPECULATIVE_METHOD\",\"num_speculative_tokens\":$NUM_SPECULATIVE_TOKENS"
  if [[ -n "${DRAFT_MODEL:-}" ]]; then
    SPECULATIVE_CONFIG="$SPECULATIVE_CONFIG,\"model\":\"$DRAFT_MODEL\""
  fi
  SPECULATIVE_CONFIG="$SPECULATIVE_CONFIG}"
  args+=(--speculative-config "$SPECULATIVE_CONFIG")
fi

if [[ "$ENABLE_TOOLS" == "1" ]]; then
  args+=(
    --enable-auto-tool-choice
    --tool-call-parser qwen3_coder
    --reasoning-parser qwen3
  )
fi

if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "$VLLM_EXTRA_ARGS"
  args+=("${EXTRA_ARGS[@]}")
fi

export PATH="/data/miniforge3/envs/$CONDA_ENV/bin:$PATH"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

printf 'Model: %s\nName: %s\nPort: %s\nGPUs: %s\nTP: %s\nCUDA Graph: %s\nSpeculative: %s\n' \
  "$MODEL_PATH" "$MODEL_NAME" "$PORT" "$GPU_IDS" "$TP_SIZE" \
  "$ENABLE_CUDA_GRAPH" "${SPECULATIVE_CONFIG:-none}"
exec "$PYTHON" "${args[@]}"
