#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY=$ROOT/.venv/bin/python
export PYTHONPATH=$ROOT:$ROOT/gptvq_quant/gptvq
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while kill -0 2987160 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] run1 finished, exporting best_cs.pt ..."

$PY $ROOT/scripts/export_best_cs_to_shards.py \
  --base-shards $ROOT/paired_runs/b0_gptvq_w3_s4_wiki128/v1_shards \
  --cs-pt $ROOT/paired_runs/e2e_r1_lrc2e4_lrs5e4/best_cs.pt \
  --out-shards $ROOT/paired_runs/r1_best_shards

ln -sfn $ROOT/paired_runs/r1_best_shards $ROOT/paired_runs/work_r1_best/v1_shards
$PY $ROOT/scripts/assemble_and_compress.py \
  --work-dir $ROOT/paired_runs/work_r1_best \
  --final-dir $ROOT/eval_models/r1_best_v2
chmod -R a+rX $ROOT/eval_models/r1_best_v2

CUDA_VISIBLE_DEVICES=4 $PY $ROOT/scripts/eval_v2_ppl.py \
  --model-dirs $ROOT/eval_models/r1_best_v2 \
  --device cuda:0 \
  --out-json $ROOT/eval_models/r1_best_v2_ppl.json > $ROOT/eval_models/r1_best_v2_ppl.log 2>&1

echo "[$(date +%T)] R1_AUTO_EVAL_DONE $(cat $ROOT/eval_models/r1_best_v2_ppl.json)"
