#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?Usage: run_robotlab_eval.sh MODEL_PATH MODEL_NAME PORT [GPU_IDS] [SAVE_NAME] [DTYPE]}"
MODEL_NAME="${2:?Model name is required}"
PORT="${3:?Port is required}"
GPU_IDS="${4:-2,3}"
SAVE_NAME="${5:-robot-lab-v2t8-$MODEL_NAME}"
DTYPE="${6:-bfloat16}"
CONDA_ENV="${CONDA_ENV:-yuhui_aqlm}"
PYTHON="/data/miniforge3/envs/$CONDA_ENV/bin/python"
KIT_ROOT="${KIT_ROOT:-/data/yuhui/workspace/tau2-robot-testkit/tau2-robot-testkit}"
RUN_DIR="${RUN_DIR:-/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit/evaluation/$SAVE_NAME}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-12288}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
CAPTURE_SIZES="${CAPTURE_SIZES:-1,2,4,8,16}"
SERVICE_PID=""

[[ -d "$MODEL_PATH" ]]
[[ -x "$PYTHON" ]]
[[ -x "$KIT_ROOT/drivers/run_tau2_robotlab.sh" ]]
mkdir -p "$RUN_DIR"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-${#GPU_ARRAY[@]}}"
QUANTIZATION_ARGS=()
if [[ -n "${QUANTIZATION:-}" ]]; then
  QUANTIZATION_ARGS=(--quantization "$QUANTIZATION")
fi

if curl --silent --fail "http://127.0.0.1:$PORT/v1/models" > "$RUN_DIR/models.json" 2>/dev/null; then
  if [[ "$(cat "$RUN_DIR/models.json")" != *"\"id\":\"$MODEL_NAME\""* ]]; then
    printf '端口 %s 已被其他模型占用：%s\n' "$PORT" "$(cat "$RUN_DIR/models.json")" >&2
    exit 1
  fi
  printf '复用服务：%s，端口 %s\n' "$MODEL_NAME" "$PORT"
else
  printf '启动服务：%s，GPU %s，PP=%s\n' "$MODEL_NAME" "$GPU_IDS" "$PIPELINE_PARALLEL_SIZE"
  PATH="/data/miniforge3/envs/$CONDA_ENV/bin:$PATH" \
  HF_HUB_OFFLINE=1 \
  HF_DATASETS_OFFLINE=1 \
  CUDA_VISIBLE_DEVICES="$GPU_IDS" \
  PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  nohup "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --dtype "$DTYPE" \
    --pipeline-parallel-size "$PIPELINE_PARALLEL_SIZE" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --attention-backend TRITON_ATTN \
    --tool-call-parser qwen3_xml \
    --enable-auto-tool-choice \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --compilation-config "{\"cudagraph_capture_sizes\":[${CAPTURE_SIZES}]}" \
    "${QUANTIZATION_ARGS[@]}" \
    --trust-remote-code \
    > "$RUN_DIR/service.log" 2>&1 &
  SERVICE_PID="$!"

  ready="0"
  for _ in {1..180}; do
    if curl --silent --fail "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      ready="1"
      break
    fi
    if [[ -n "$SERVICE_PID" ]] && ! kill -0 "$SERVICE_PID" 2>/dev/null; then
      printf '服务启动失败：%s\n' "$RUN_DIR/service.log" >&2
      exit 1
    fi
    sleep 5
  done
  [[ "$ready" == "1" ]] || { printf '服务启动超时\n' >&2; exit 1; }
fi

printf '验证中文生成...\n'
curl --silent --show-error --fail-with-body \
  -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"请用中文简要介绍三种成都美食。\"}],\"max_tokens\":256,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  > "$RUN_DIR/chinese_smoke.json"

"$PYTHON" - "$RUN_DIR/chinese_smoke.json" <<'PY'
import json
import sys
from pathlib import Path
response = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
message = response['choices'][0]['message']
content = message.get('content') or ''
assert len(content.strip()) >= 20, response
assert response['choices'][0]['finish_reason'] in ('stop', 'length'), response
print('中文生成验证通过：', content.strip()[:100])
PY

printf '验证工具调用...\n'
for attempt in 1 2 3; do
  if curl --silent --show-error --fail-with-body \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"请调用工具查询北京今天的天气。\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"查询指定城市的天气\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"tool_choice\":\"auto\",\"max_tokens\":256,\"temperature\":0}" \
    > "$RUN_DIR/tool_smoke.json"; then
    break
  fi
  cat "$RUN_DIR/tool_smoke.json" >&2
  [[ "$attempt" == "3" ]] && exit 1
  sleep 10
done

"$PYTHON" - "$RUN_DIR/tool_smoke.json" <<'PY'
import json
import sys
from pathlib import Path
response = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
choice = response['choices'][0]
message = choice['message']
assert choice['finish_reason'] == 'tool_calls', response
assert message.get('tool_calls'), response
print('工具调用验证通过：', message['tool_calls'][0]['function'])
PY

printf '运行 robot_lab：10 题 × 8 试次，结果目录：%s\n' "$SAVE_NAME"
"$KIT_ROOT/drivers/run_tau2_robotlab.sh" "$MODEL_NAME" "$PORT" "$SAVE_NAME" \
  > "$RUN_DIR/eval.log" 2>&1

printf '评测完成：%s\n' "$KIT_ROOT/tau2-bench/data/simulations/$SAVE_NAME/results.json"
printf '服务日志：%s\n' "$RUN_DIR/service.log"
printf '评测日志：%s\n' "$RUN_DIR/eval.log"
