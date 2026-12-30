#!/bin/bash
# GPTVQ 4-bit VQ quantization for Qwen3.8-27B (based on run_qwen38.sh w2 recipe, wbits 2->4)
# Dense output directly evaluable with: qwen.py <output> wikitext2 --no-quant --wbits 16

set -u
cd "$(dirname "$0")/gptvq"
export PYTHONPATH="$(pwd)"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY=/data/miniforge3/envs/yuhui_aqlm/bin/python
MODEL_PATH="${MODEL_PATH:-/data/models/Qwen3.8-27B}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/models/Qwen3.8-27B-GPTVQ-Int4}"
CKPT="${OUTPUT_DIR}-ckpt"
RETRIES="${RETRIES:-10}"
GPUS="${GPUS:-0,2,3,4}"

for attempt in $(seq 1 "$RETRIES"); do
  PARALLEL=$(awk -F, '{print NF}' <<< "$GPUS")
  RESUME_ARG=()
  if [ -f "$CKPT/quant_meta.json" ]; then
    RESUME_ARG=(--resume "$CKPT")
  fi
  echo "[attempt $attempt $(date +%H:%M:%S)] GPUs=$GPUS parallel=$PARALLEL resume=${RESUME_ARG[*]:-no}"
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" qwen.py "$MODEL_PATH" wikitext2 \
    --parallel "$PARALLEL" \
    --use-vq \
    --wbits 4 --vq-dim 2 --groupsize 4096 \
    --columns-per-group 256 \
    --assignment-chunk-size 8192 \
    --vq-scaling-blocksize 64 \
    --codebook-bitwidth 8 --quantize-per-codebook \
    --kmeans-init-method mahalanobis --kmeans-iters 100 \
    --hessian-weighted-lookups \
    --include-m-step \
    --nsamples 128 \
    --export-dir "${EXPORT_SHARDS:-/data/models/Qwen3.8-27B-GPTVQ-Int4-export-shards}" \
    "${RESUME_ARG[@]}" \
    --output-dir "$OUTPUT_DIR" \
    "$@" && { echo "QUANT_SUCCESS"; exit 0; }
  echo "[attempt $attempt] failed; retrying in 120s"
  sleep 120
done
echo "ALL_ATTEMPTS_FAILED"
exit 1
