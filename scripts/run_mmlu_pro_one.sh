#!/usr/bin/env bash
# Usage: run_mmlu_pro_one.sh MODEL_DIR SERVED_NAME PORT GPU_ID SHORT_NAME
set -euo pipefail
MODEL_DIR="$1"
SERVED_NAME="$2"
PORT="$3"
GPU_ID="$4"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
SHORT_NAME="$5"

ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
PY_VLLM=/data/yuhui/envs/yuhui_gptvq/bin/python
RESULT_DIR=$ROOT/mmlu_pro_results/$SHORT_NAME
mkdir -p "$RESULT_DIR"

if curl --silent --fail "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "Port $PORT already serving; refusing." >&2
  exit 1
fi
FREE_MB=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
if [ "$FREE_MB" -lt 28000 ]; then
  echo "GPU $GPU_ID free memory ${FREE_MB} MiB < 28000 MiB; refusing." >&2
  exit 1
fi

cd "$PLUGIN_DIR"
export PATH="/data/yuhui/envs/yuhui_gptvq/bin:/usr/local/cuda-13.0/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions"
true
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PLUGIN_DIR"

setsid "$PY_VLLM" -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port "$PORT" \
  --model "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
  --quantization gptvq --dtype bfloat16 --gpu-memory-utilization 0.85 \
  --max-model-len 12288 --max-num-batched-tokens 16384 --max-num-seqs 16 \
  --attention-backend TRITON_ATTN \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  > "$RESULT_DIR/server.log" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$RESULT_DIR/server.pid"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -TERM -- -"$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    sleep 5
    kill -KILL -- -"$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 180); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  if [ "$code" = "200" ]; then ready=1; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM server died; see $RESULT_DIR/server.log" >&2
    exit 1
  fi
  sleep 5
done
[ "$ready" = "1" ] || { echo "vLLM startup timeout" >&2; exit 1; }
echo "[$(date +%T)] vLLM ready on port $PORT for $SERVED_NAME, starting lm_eval docker ..."

docker run --rm --net host \
  -v "$RESULT_DIR:/results" -w /results \
  harbor.xffuture.com/llm-optimize-algo/lmeval_test:v0.0.2 \
  env HF_DATASETS_OFFLINE=1 OPENAI_API_KEY=None \
  lm_eval --model local-chat-completions --tasks mmlu_pro \
  --model_args "model=$SERVED_NAME,base_url=http://127.0.0.1:$PORT/v1/chat/completions,num_concurrent=32" \
  --apply_chat_template --limit 100 --output_path /results

python3 - "$RESULT_DIR" "$SERVED_NAME" <<'PY'
import glob, json, sys
res_dir, served = sys.argv[1], sys.argv[2]
paths = sorted(glob.glob(f"{res_dir}/**/*.json", recursive=True))
rp = [p for p in paths if "results_" in p][-1]
r = json.load(open(rp))["results"]
total = r["mmlu_pro"]["exact_match,custom-extract"]
stderr = r["mmlu_pro"]["exact_match_stderr,custom-extract"]
subjects = {k[len("mmlu_pro_"):]: v["exact_match,custom-extract"] for k, v in r.items() if k.startswith("mmlu_pro_")}
lines = [f"总分={total:.4f} ±{stderr:.4f} (from {rp})"]
for k in sorted(subjects):
    lines.append(f"  {k:20s} {subjects[k]:.4f}")
out = "\n".join(lines)
print(out)
open(f"{res_dir}/summary.txt", "w").write(out + "\n")
PY
echo "[$(date +%T)] MMLU_PRO_DONE $SHORT_NAME"
