#!/usr/bin/env bash
# Usage: ppl_pipeline.sh <train_pid> <run_dir> <best_shards_dir> <work_dir> <v2_dir> <gpu_id>
set -euo pipefail
TPID=$1
RUN_DIR=$2
SHARDS_DIR=$3
WORK_DIR=$4
V2_DIR=$5
GPU=$6
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY=$ROOT/.venv/bin/python
export PYTHONPATH=$ROOT:$ROOT/gptvq_quant/gptvq
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while kill -0 "$TPID" 2>/dev/null; do sleep 15; done
echo "[$(date +%T)] Training pid $TPID exited, exporting best_cs.pt -> $SHARDS_DIR"
$PY $ROOT/scripts/export_best_cs_to_shards.py \
  --base-shards $ROOT/paired_runs/b0_gptvq_w3_s4_wiki128/v1_shards \
  --cs-pt $RUN_DIR/best_cs.pt \
  --out-shards $SHARDS_DIR

mkdir -p "$WORK_DIR"
ln -sfn "$SHARDS_DIR" "$WORK_DIR/v1_shards"
$PY $ROOT/scripts/assemble_and_compress.py --work-dir "$WORK_DIR" --final-dir "$V2_DIR"
chmod -R a+rX "$V2_DIR"
rm -rf "$WORK_DIR/v1_full"

CUDA_VISIBLE_DEVICES=$GPU $PY $ROOT/scripts/eval_v2_ppl.py \
  --model-dirs "$V2_DIR" --device cuda:0 \
  --out-json "${V2_DIR}_v2_ppl.json" > "${V2_DIR}_v2_ppl.log" 2>&1
echo "[$(date +%T)] PPL_ONLY_DONE ${V2_DIR}: $(cat ${V2_DIR}_v2_ppl.json)"
