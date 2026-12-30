#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY=$ROOT/.venv/bin/python
export PYTHONPATH=$ROOT:$ROOT/gptvq_quant/gptvq
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while kill -0 3030028 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] run2 finished, exporting best_cs.pt ..."

$PY $ROOT/scripts/export_best_cs_to_shards.py   --base-shards $ROOT/paired_runs/b0_gptvq_w3_s4_wiki128/v1_shards   --cs-pt $ROOT/paired_runs/e2e_r2_ste_lrc1e3_lrs5e4/best_cs.pt   --out-shards $ROOT/paired_runs/r2_best_shards

mkdir -p $ROOT/paired_runs/work_r2_best
ln -sfn $ROOT/paired_runs/r2_best_shards $ROOT/paired_runs/work_r2_best/v1_shards
$PY $ROOT/scripts/assemble_and_compress.py   --work-dir $ROOT/paired_runs/work_r2_best   --final-dir $ROOT/eval_models/r2_best_v2
chmod -R a+rX $ROOT/eval_models/r2_best_v2

CUDA_VISIBLE_DEVICES=6 $PY $ROOT/scripts/eval_v2_ppl.py   --model-dirs $ROOT/eval_models/r2_best_v2   --device cuda:0   --out-json $ROOT/eval_models/r2_best_v2_ppl.json > $ROOT/eval_models/r2_best_v2_ppl.log 2>&1

PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions"
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH"
(cd "$PLUGIN_DIR" && CUDA_VISIBLE_DEVICES=6 PYTHONPATH="$PLUGIN_DIR" /data/yuhui/envs/yuhui_gptvq/bin/python -u   $ROOT/scripts/bench_gptvq_speed.py --model $ROOT/eval_models/r2_best_v2 --skip-ppl --output $ROOT/eval_models/r2_best_v2_speed.json)   > $ROOT/eval_models/r2_best_v2_speed.log 2>&1

echo "[$(date +%T)] speed bench done, running robot_lab on GPU 6 ..."
sleep 15
bash $ROOT/scripts/run_gptvq_robotlab.sh $ROOT/eval_models/r2_best_v2 r2-best-e2ecs 18401 6 $ROOT/eval_models/robotlab_r2_gpu6
echo "[$(date +%T)] R2_PIPELINE_ALL_DONE"
