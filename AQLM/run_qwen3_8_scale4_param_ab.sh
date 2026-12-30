#!/usr/bin/env bash
# scale4 第 0 层参数 A/B 实验 (不重新全重量化)。
# 用法: bash run_qwen3_8_scale4_param_ab.sh {beam4|beam8|budget|init}
# 每个变体独立 checkpoint/日志目录, 不影响生产 scale4 checkpoint。
# 与生产 run_qwen3_8_aqlm_3bit_scale4.sh 的差异仅在于变体追加的参数。
set -euo pipefail

VARIANT="${1:?Usage: $0 beam4/beam8/budget/init}"
AQLM_ROOT="/data/yuhui/soft/AQLM"
MODEL_PATH="/data/models/Qwen3.8-27B"
CALIBRATION="/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt"
PYTHON="/data/miniforge3/envs/yuhui_aqlm/bin/python"
AB_ROOT="$AQLM_ROOT/experiments/qwen3_8_3bit_scale4/param_ab/$VARIANT"
QUANT_DIR="$AB_ROOT/quant_output"
LOG_DIR="$AB_ROOT/logs"
VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"

case "$VARIANT" in
  beam4)  EXTRA_ARGS=(--beam_size=4) ;;
  beam8)  EXTRA_ARGS=(--beam_size=8) ;;
  budget) EXTRA_ARGS=(--steps_per_epoch=20 --max_epochs=30) ;;
  init)   EXTRA_ARGS=(--init_max_iter=100 --init_max_points_per_centroid=256) ;;
  *) echo "unknown variant: $VARIANT" >&2; exit 2 ;;
esac

[[ -f "$QUANT_DIR/0.pth" ]] && { echo "variant $VARIANT already done: $QUANT_DIR/0.pth"; exit 0; }
mkdir -p "$QUANT_DIR" "$LOG_DIR"
IFS=',' read -r -a VISIBLE_DEVICE_ARRAY <<< "$VISIBLE_DEVICES"
DEVICE_ARGS=()
for index in "${!VISIBLE_DEVICE_ARRAY[@]}"; do
  DEVICE_ARGS+=("cuda:$index")
done

cd "$AQLM_ROOT"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES="$VISIBLE_DEVICES" \
PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PYTHON" main.py "$MODEL_PATH" "$CALIBRATION" \
    --nsamples=256 --val_size=16 --model_seqlen=2048 \
    --num_codebooks=3 --nbits_per_codebook=8 \
    --in_group_size=8 --out_group_size=1 --scale_nbits=4 \
    --init_max_iter=10 --init_max_points_per_centroid=64 \
    --init_block_size_vals=67108864 \
    --steps_per_epoch=5 --max_epochs=10 --relative_mse_tolerance=0.01 \
    --finetune_max_epochs=3 --finetune_early_stop=2 --finetune_batch_size=8 \
    --local_batch_size=1 --finetune_keep_best --true-sequential \
    --offload_activations --save="$QUANT_DIR" \
    --skip_eval --attn_implementation=eager \
    --max_layers=1 \
    --devices "${DEVICE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    > "$LOG_DIR/quant.log" 2>&1

grep -o "'out_loss'[^}]*" "$LOG_DIR/quant.log" | tail -1
echo "variant $VARIANT done. log: $LOG_DIR/quant.log"
