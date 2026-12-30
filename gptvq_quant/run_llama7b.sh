#!/bin/bash
# GPTVQ 2-bit on Llama-2-7b-hf: method comparison (orig block-scaling vs rdiag2)
#
# Usage:
#   METHOD=orig  GPU=0 bash run_llama7b.sh > llama7b_w2_orig.log 2>&1
#   METHOD=rdiag2 GPU=1 bash run_llama7b.sh > llama7b_w2_rdiag2.log 2>&1

set -u
cd "$(dirname "$0")/gptvq"
export PYTHONPATH="$(pwd)"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

METHOD="${METHOD:-orig}"
GPU="${GPU:-0}"
MODEL=/data/models/Llama/Llama-2-7b-hf
RETRIES="${RETRIES:-3}"

EXTRA=()
if [ "$METHOD" = "rdiag2" ]; then
  EXTRA=(--vq-scaling-blocksize -1 --vq-train-metric rdiag2 --vq-assign-metric rdiag2)
fi

for attempt in $(seq 1 "$RETRIES"); do
  echo "[attempt $attempt $(date +%H:%M:%S)] GPU=$GPU method=$METHOD"
  CUDA_VISIBLE_DEVICES=$GPU ../venv/bin/python llama.py "$MODEL" wikitext2 \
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
    "${EXTRA[@]}" && { echo "QUANT_SUCCESS"; exit 0; }
  echo "[attempt $attempt] failed; retrying in 60s"
  sleep 60
done
echo "ALL_ATTEMPTS_FAILED"
exit 1
