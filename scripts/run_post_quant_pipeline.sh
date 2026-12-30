#!/bin/bash
set -euo pipefail

WORK_DIR="${1:-/data/yuhui/soft/GPTVQ_AQLM_Mix/full_quant_work}"
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY_ALGO="$ROOT/.venv/bin/python"
PY_VLLM=/data/yuhui/envs/yuhui_gptvq/bin/python
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
PPL_CODE=/data/yuhui/soft/ppl_eval_package/code

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=5

# 1. Compute final model name with acceleration tag and time annotation
FINAL_DIR=$($PY_ALGO - "$WORK_DIR" <<'PY'
import json, sys
from pathlib import Path
from datetime import datetime
wd = Path(sys.argv[1])
q = json.loads((wd / "QUANT_DONE.json").read_text())
qsec = float(q["quant_seconds"])
h = int(qsec // 3600); m = int((qsec % 3600) // 60)
start_ts = (wd / "QUANT_START_EPOCH").exists() and int((wd / "QUANT_START_EPOCH").read_text().strip())
dt = datetime.fromtimestamp(start_ts) if start_ts else datetime.now()
tag = dt.strftime("%Y%m%d-%H%M")
print(f"/data/models/Qwen3.8-27B-GPTVQ-w3-s16CsRefine-mix-fastGEMV-{tag}-q{h}h{m:02d}m")
PY
)
START_DT=$(date -d "@$(cat "$WORK_DIR/QUANT_START_EPOCH")" '+%F %T' 2>/dev/null || date '+%F %T')
END_DT=$(date -d "@$(stat -c %Y "$WORK_DIR/QUANT_DONE.json")" '+%F %T')
echo "$FINAL_DIR" > "$WORK_DIR/FINAL_DIR.txt"
echo "[$(date +%T)] FINAL_DIR=$FINAL_DIR START=$START_DT END=$END_DT"

# 2. Assemble v1 and compress to format v2
if [ ! -f "$FINAL_DIR/model.safetensors" ] || [ ! -f "$FINAL_DIR/vq_config.json" ]; then
  "$PY_ALGO" -u "$ROOT/scripts/assemble_and_compress.py" \
    --work-dir "$WORK_DIR" --final-dir "$FINAL_DIR" \
    > "$WORK_DIR/assemble_compress.log" 2>&1
fi
ln -sfn "$FINAL_DIR" /data/models/Qwen3.8-27B-GPTVQ-w3-s16CsRefine-mix-fastGEMV

"$PY_ALGO" "$ROOT/scripts/write_model_readme.py" \
  --work-dir "$WORK_DIR" --final-dir "$FINAL_DIR" \
  --start-datetime "$START_DT" --end-datetime "$END_DT"

# 3. Decode to dense BF16 for aligned PPL
DENSE_DIR="$WORK_DIR/dense_bf16"
if [ ! -f "$DENSE_DIR/model.safetensors" ]; then
  echo "[$(date +%T)] Decoding packed v2 model to dense BF16 at $DENSE_DIR ..."
  "$PY_ALGO" "$PPL_CODE/vqexport_decode.py" "$FINAL_DIR" --write "$DENSE_DIR" \
    > "$WORK_DIR/decode_dense.log" 2>&1
fi

# 4. BF16 anchor PPL in this exact environment (skip if already measured)
if [ ! -s "$WORK_DIR/ppl_dense_bf16_anchor.log" ]; then
  echo "[$(date +%T)] Running BF16 anchor aligned PPL on GPU 5 ..."
  "$PY_ALGO" -u "$ROOT/scripts/run_aligned_ppl_fixed.py" --model /data/models/Qwen3.8-27B \
    > "$WORK_DIR/ppl_dense_bf16_anchor.log" 2>&1 || echo "BF16 anchor PPL failed (non-fatal)"
fi

# 5. Aligned dense PPL for our model (primary precision metric)
echo "[$(date +%T)] Running aligned dense PPL for our model on GPU 5 ..."
"$PY_ALGO" -u "$ROOT/scripts/run_aligned_ppl_fixed.py" --model "$DENSE_DIR" \
  > "$WORK_DIR/ppl_dense_ours.log" 2>&1

"$PY_ALGO" "$ROOT/scripts/write_model_readme.py" \
  --work-dir "$WORK_DIR" --final-dir "$FINAL_DIR" \
  --start-datetime "$START_DT" --end-datetime "$END_DT"

# 6. vLLM packed speed benchmark + packed prompt-logprob PPL (GPU 5)
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions"
export PYTHONPATH="$PLUGIN_DIR"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1
export PATH="/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH"

sleep 10
echo "[$(date +%T)] Running vLLM packed speed + PPL for our model ..."
(cd "$PLUGIN_DIR" && "$PY_VLLM" -u "$ROOT/scripts/bench_gptvq_speed.py" \
  --model "$FINAL_DIR" --output "$WORK_DIR/vllm_speed_ours.json") \
  > "$WORK_DIR/vllm_speed_ours.log" 2>&1 || echo "vLLM bench ours failed (non-fatal)"

sleep 10
echo "[$(date +%T)] Running vLLM speed + PPL for historical GPTVQ-w3 baseline ..."
(cd "$PLUGIN_DIR" && "$PY_VLLM" -u "$ROOT/scripts/bench_gptvq_speed.py" \
  --model /data/models/qwen3.8-27b-gptvq-w3-agent-vqexport-int8-20261214 \
  --output "$WORK_DIR/vllm_speed_baseline_w3agent.json") \
  > "$WORK_DIR/vllm_speed_baseline_w3agent.log" 2>&1 || echo "vLLM bench baseline failed (non-fatal)"

"$PY_ALGO" "$ROOT/scripts/write_model_readme.py" \
  --work-dir "$WORK_DIR" --final-dir "$FINAL_DIR" \
  --start-datetime "$START_DT" --end-datetime "$END_DT"

# 7. robot_lab 10 x 8 on GPU 5
sleep 15
echo "[$(date +%T)] Running robot_lab evaluation on GPU 5 ..."
if SAVE_NAME="robotlab-$(basename "$FINAL_DIR" | tr '[:upper:]' '[:lower:]' | cut -c1-40)" \
  bash "$ROOT/scripts/run_gptvq_robotlab.sh" \
    "$FINAL_DIR" "$(basename "$FINAL_DIR")" 18395 5 "$WORK_DIR/robot_lab" \
    > "$WORK_DIR/robot_lab_runner.log" 2>&1; then
  echo "robot_lab finished"
else
  echo "robot_lab failed or partial (see $WORK_DIR/robot_lab/)"
fi

"$PY_ALGO" "$ROOT/scripts/write_model_readme.py" \
  --work-dir "$WORK_DIR" --final-dir "$FINAL_DIR" \
  --start-datetime "$START_DT" --end-datetime "$END_DT"

touch "$WORK_DIR/ALL_PIPELINE_DONE"
echo "[$(date +%T)] ALL_PIPELINE_DONE -> $FINAL_DIR"
