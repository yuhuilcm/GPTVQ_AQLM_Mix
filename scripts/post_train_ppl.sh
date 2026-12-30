#!/usr/bin/env bash
# Usage: post_train_ppl.sh <run_dir_name> <best_shards_dir> <work_dir> <v2_dir> <gpu_id>
set -euo pipefail
RUN_NAME=$1
SHARDS_DIR=$2
WORK_DIR=$3
V2_DIR=$4
GPU=$5
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
RUN_DIR=$ROOT/paired_runs/$RUN_NAME
PY=$ROOT/.venv/bin/python
export PYTHONPATH=$ROOT:$ROOT/gptvq_quant/gptvq
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while true; do
  if [ -s "$RUN_DIR/e2e_train_summary.json" ] && ! pgrep -f "out-shard-dir $RUN_DIR " >/dev/null; then
    break
  fi
  sleep 20
done
echo "[$(date +%T)] $RUN_NAME done, exporting best_cs.pt"
$PY $ROOT/scripts/export_best_cs_to_shards.py \
  --base-shards $ROOT/paired_runs/b0_gptvq_w3_s4_wiki128/v1_shards \
  --cs-pt $RUN_DIR/best_cs.pt \
  --out-shards "$SHARDS_DIR"
mkdir -p "$WORK_DIR"
ln -sfn "$SHARDS_DIR" "$WORK_DIR/v1_shards"
$PY $ROOT/scripts/assemble_and_compress.py --work-dir "$WORK_DIR" --final-dir "$V2_DIR"
chmod -R a+rX "$V2_DIR"
rm -rf "$WORK_DIR/v1_full"
CUDA_VISIBLE_DEVICES=$GPU $PY $ROOT/scripts/eval_v2_ppl.py \
  --model-dirs "$V2_DIR" --device cuda:0 \
  --out-json "${V2_DIR}_v2_ppl.json"
echo "[$(date +%T)] POST_TRAIN_PPL_DONE $V2_DIR: $(cat ${V2_DIR}_v2_ppl.json)"
