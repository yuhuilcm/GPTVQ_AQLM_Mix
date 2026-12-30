#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?Usage: run_gptvq_robotlab.sh MODEL_PATH MODEL_NAME PORT GPU_ID RUN_DIR}"
MODEL_NAME="${2:?Model name required}"
PORT="${3:-18395}"
GPU_ID="${4:-5}"
RUN_DIR="${5:?Run dir required}"
SAVE_NAME="${SAVE_NAME:-robotlab-gptvq-$(basename "$MODEL_PATH")}"

PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
PYTHON=/data/yuhui/envs/yuhui_gptvq/bin/python
KIT_ROOT=/data/yuhui/workspace/tau2-robot-testkit/tau2-robot-testkit

mkdir -p "$RUN_DIR"
if curl --silent --fail "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
  echo "Port $PORT is already serving an HTTP model service; refusing to reuse." >&2
  exit 1
fi
SERVICE_PID=""

trap 'if [[ -n "$SERVICE_PID" ]]; then kill -TERM -- -"$SERVICE_PID" 2>/dev/null || kill -TERM "$SERVICE_PID" 2>/dev/null || true; sleep 5; kill -KILL -- -"$SERVICE_PID" 2>/dev/null || true; fi' EXIT

cd "$PLUGIN_DIR"
PATH="/data/yuhui/envs/yuhui_gptvq/bin:/usr/local/cuda-13.0/bin:$PATH" \
CUDA_HOME=/usr/local/cuda-13.0 \
TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions" \
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
VLLM_USE_FLASHINFER_SAMPLER=0 \
CUDA_VISIBLE_DEVICES="$GPU_ID" \
PYTHONPATH="$PLUGIN_DIR" \
setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port "$PORT" \
  --model "$MODEL_PATH" --served-model-name "$MODEL_NAME" \
  --quantization gptvq --dtype bfloat16 \
  --max-model-len 12288 --max-num-batched-tokens 8192 --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 --attention-backend TRITON_ATTN \
  --tool-call-parser qwen3_xml --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16]}' \
  > "$RUN_DIR/service.log" 2>&1 &
SERVICE_PID=$!
echo "$SERVICE_PID" > "$RUN_DIR/server.pid"

ready=0
for _ in $(seq 1 180); do
  if curl --silent --fail "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then echo "Service died; see $RUN_DIR/service.log" >&2; exit 1; fi
  sleep 5
done
[[ "$ready" == "1" ]] || { echo "Service startup timeout" >&2; exit 1; }

curl --silent --show-error --fail-with-body \
  -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"请用中文简要介绍三种成都美食。\"}],\"max_tokens\":256,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  > "$RUN_DIR/chinese_smoke.json"

"$PYTHON" - "$RUN_DIR/chinese_smoke.json" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
m = r['choices'][0]['message']
c = m.get('content') or ''
assert len(c.strip()) >= 20, r
print('中文生成验证通过：', c.strip()[:100])
PY

curl --silent --show-error --fail-with-body \
  -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"请调用工具查询北京今天的天气。\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"查询指定城市的天气\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"tool_choice\":\"auto\",\"max_tokens\":256,\"temperature\":0}" \
  > "$RUN_DIR/tool_smoke.json"

"$PYTHON" - "$RUN_DIR/tool_smoke.json" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
ch = r['choices'][0]
assert ch['finish_reason'] == 'tool_calls', r
assert ch['message'].get('tool_calls'), r
print('工具调用验证通过')
PY

"$KIT_ROOT/drivers/run_tau2_robotlab.sh" "$MODEL_NAME" "$PORT" "$SAVE_NAME" > "$RUN_DIR/eval.log" 2>&1
cp "$KIT_ROOT/tau2-bench/data/simulations/$SAVE_NAME/results.json" "$RUN_DIR/results.json"
echo "ROBOTLAB_DONE -> $RUN_DIR/results.json"
