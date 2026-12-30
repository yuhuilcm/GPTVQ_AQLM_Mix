#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Edit the values in this section for your machine and experiment.
MODEL_PATH="/data2/models/llama-models/Llama-2-7b-hf"
DATASET="wikitext2"
GPU_ID="0"
OUTPUT_DIR="$SCRIPT_DIR/outputs/llama2_7b_gptvq_hessian_rdiag2_w2d2"

NSAMPLES="128"
SEED="0"
PERCDAMP="0.01"
WBITS="2"
VQ_DIM="2"
GROUP_SIZE="2048"
COLUMNS_PER_GROUP="256"
KMEANS_INIT="mahalanobis"
KMEANS_ITERS="100"
TRAIN_METRIC="rdiag2"
ASSIGN_METRIC="rdiag2"
METRIC_EPS="1e-12"

mkdir -p "$OUTPUT_DIR"
cd "$SCRIPT_DIR"

echo "GPTVQ Hessian-only"
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET"
echo "GPU: $GPU_ID"
echo "Train metric: $TRAIN_METRIC"
echo "Assignment metric: $ASSIGN_METRIC"
echo "Output: $OUTPUT_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" python llama_hessian.py "$MODEL_PATH" "$DATASET" \
  --seed "$SEED" \
  --nsamples "$NSAMPLES" \
  --percdamp "$PERCDAMP" \
  --wbits "$WBITS" \
  --use-vq \
  --vq-dim "$VQ_DIM" \
  --groupsize "$GROUP_SIZE" \
  --columns-per-group "$COLUMNS_PER_GROUP" \
  --kmeans-init-method "$KMEANS_INIT" \
  --kmeans-iters "$KMEANS_ITERS" \
  --include-m-step \
  --vq-train-metric "$TRAIN_METRIC" \
  --vq-assign-metric "$ASSIGN_METRIC" \
  --vq-metric-eps "$METRIC_EPS" \
  --vq-scaling-blocksize -1 \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/run.log"
