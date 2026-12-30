#!/bin/bash
cd /data/yuhui/soft/GPTVQ_AQLM_Mix
while kill -0 4088035 2>/dev/null; do sleep 30; done
sleep 10
while true; do
  used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -lt 1500 ]; then break; fi
  sleep 15
done

PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
MODEL=/data/yuhui/soft/GPTVQ_AQLM_Mix/eval_models/HYB_W3F_C3q1-v2
echo "[$(date +%T)] starting speed bench on GPU 3"
CUDA_VISIBLE_DEVICES=3 CUDA_HOME=/usr/local/cuda-13.0 \
PATH=/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH \
TORCH_EXTENSIONS_DIR=$PLUGIN_DIR/.cache/torch_extensions \
PYTHONPATH=$PLUGIN_DIR \
VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
/data/yuhui/envs/yuhui_gptvq/bin/python scripts/bench_gptvq_speed.py \
  --model "$MODEL" --skip-ppl \
  --output /data/yuhui/soft/GPTVQ_AQLM_Mix/results/speed_hyb_w3f_c3q1.json \
  > /data/yuhui/soft/GPTVQ_AQLM_Mix/logs/speed_hyb_w3f_c3q1.log 2>&1
echo "[$(date +%T)] speed bench rc=$?"

# Wait for GPU 3 to be clean again before MMLU
while true; do
  used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -lt 1500 ]; then break; fi
  sleep 15
done

echo "[$(date +%T)] starting MMLU-Pro on GPU 3 for HYB_W3F_C3q1"
bash scripts/run_mmlu_pro_one.sh "$MODEL" qwen38-hybw3fc3q1 8034 3 hyb_w3f_c3q1_gpu3 > /data/yuhui/soft/GPTVQ_AQLM_Mix/mmlu_pro_hybw3fc3q1_gpu3.log 2>&1
grep "总分=" /data/yuhui/soft/GPTVQ_AQLM_Mix/mmlu_pro_hybw3fc3q1_gpu3.log || tail -n 10 /data/yuhui/soft/GPTVQ_AQLM_Mix/mmlu_pro_hybw3fc3q1_gpu3.log
