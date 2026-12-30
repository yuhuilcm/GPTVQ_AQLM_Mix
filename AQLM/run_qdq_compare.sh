#!/usr/bin/env bash
# embed/lm_head QDQ 对照实验: 3 个模型依次跑 PPL (GPU 0,1) + robot_lab (GPU 2,3)
set -uo pipefail

PY=/data/miniforge3/envs/yuhui_aqlm/bin/python
AQLM=/data/yuhui/soft/AQLM
export KIT_ROOT=/data/yuhui/dataset/agent_cal/tau2-robot-testkit

run_one() {
  local MODEL_PATH="$1" NAME="$2" PORT="$3"
  echo "======== $(date +%H:%M:%S) 开始 $NAME ========"
  cd "$AQLM"
  CUDA_VISIBLE_DEVICES=0,1 VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 \
    "$PY" compute_ppl_vllm.py "$MODEL_PATH" --pp 2 \
    --output "experiments/${NAME}_ppl.json" > "experiments/${NAME}_ppl.log" 2>&1 &
  local PPL_PID=$!
  RUN_DIR="$AQLM/experiments/${NAME}_robotlab" \
    "$AQLM/run_robotlab_eval.sh" "$MODEL_PATH" "$NAME" "$PORT" 2,3 \
    > "$AQLM/experiments/${NAME}_robotlab_driver.log" 2>&1
  local ROBOT_RC=$?
  wait $PPL_PID
  # 清理本轮 vLLM 服务 (按端口找 PID, 避免误杀)
  local SPID
  SPID=$(ss -tlnp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  [ -n "$SPID" ] && kill "$SPID" 2>/dev/null
  sleep 8
  echo "======== $(date +%H:%M:%S) 完成 $NAME (robot_rc=$ROBOT_RC, ppl=$(cat "$AQLM/experiments/${NAME}_ppl.json" 2>/dev/null | grep -o '"ppl": [0-9.]*')) ========"
}

run_one /data/models/Qwen3.8-27B-GPTQ-Int4-emblm-qdq-int8  qdq-int4-int8  8399
run_one /data/models/Qwen3.8-27B-GPTQ-Int4-emblm-qdq-fp8   qdq-int4-fp8   8399
run_one /data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-beam4-packed-emblm-qdq-fp8 qdq-aqlm3-fp8 8399
echo "======== 全部对照实验完成 ========"
