#!/bin/bash
# GPTVQ quantization for Qwen3.8-27B (Qwen3_5ForCausalLM, hybrid Gated DeltaNet + full attention)
#
# Usage:
#   bash run_qwen38.sh [extra args...]
#
# Features:
#   - Multi-GPU: picks up to 4 currently-free GPUs automatically (override with GPUS=0,1,2,3)
#   - Crash-safe: checkpoints every 16 layers to <output>-ckpt/ and auto-resumes via --resume
#   - Retries up to RETRIES times if a run dies (e.g. another job grabs a GPU mid-run)
#   - VQ recipe follows the GPTVQ paper's strongest setting (4-bit, vq_dim=2,
#     block scaling + codebook quantization + M-step)

set -u
cd "$(dirname "$0")/gptvq_b"
export PYTHONPATH="$(pwd)"
export HF_ENDPOINT=https://hf-mirror.com   # HF datasets hub access
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

MODEL_PATH="${MODEL_PATH:-/data/heyingcai/gptvq-quant/models/Qwen3.8-27B}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/heyingcai/gptvq-quant/quantized/qwen3.8-27b-gptvq-w2-rdiag2-scale}"
EXPORT_SHARDS="${EXPORT_SHARDS:-/data/heyingcai/gptvq-quant/quantized/export_shards_w2rdiag2scale}"
CKPT="${OUTPUT_DIR}-ckpt"
RETRIES="${RETRIES:-10}"

for attempt in $(seq 1 "$RETRIES"); do
  if [ -z "${GPUS:-}" ]; then
    mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ' | awk -F, '$2 < 5000 {print $1}')
    USE_GPUS="$(IFS=,; echo "${FREE[*]:0:4}")"
  else
    USE_GPUS="$GPUS"
  fi
  if [ -z "$USE_GPUS" ]; then
    echo "no free GPUs; waiting 180s"; sleep 180; continue
  fi
  PARALLEL=$(awk -F, '{print NF}' <<< "$USE_GPUS")
  RESUME_ARG=()
  if [ -f "$CKPT/quant_meta.json" ]; then
    RESUME_ARG=(--resume "$CKPT")
  fi
  echo "[attempt $attempt $(date +%H:%M:%S)] GPUs=$USE_GPUS parallel=$PARALLEL resume=${RESUME_ARG[*]:-no}"
  CUDA_VISIBLE_DEVICES=$USE_GPUS ../venv/bin/python qwen.py "$MODEL_PATH" wikitext2 \
    --parallel "$PARALLEL" \
    --use-vq \
    --wbits 2 --vq-dim 2 --groupsize 4096 \
    --columns-per-group 256 \
    --assignment-chunk-size 8192 \
    --vq-scaling-blocksize 64 \
    --codebook-bitwidth 8 --quantize-per-codebook \
    --kmeans-init-method mahalanobis --kmeans-iters 100 \
    --hessian-weighted-lookups \
    --include-m-step \
    --nsamples 128 \
    --export-dir "$EXPORT_SHARDS" \
    "${RESUME_ARG[@]}" \
    --output-dir "$OUTPUT_DIR" \
    "$@" && { echo "QUANT_SUCCESS"; exit 0; }
  echo "[attempt $attempt] failed; retrying in 120s"
  sleep 120
done
echo "ALL_ATTEMPTS_FAILED"
exit 1
