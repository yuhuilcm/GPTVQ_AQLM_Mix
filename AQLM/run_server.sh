#!/usr/bin/env bash
set -euo pipefail

cd /data/yuhui/soft/AQLM

PATH=/data/miniforge3/envs/yuhui_aqlm/bin:$PATH \
HF_HUB_OFFLINE=1 \
HF_DATASETS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=2,3 \
PYTHONUNBUFFERED=1 \
VLLM_USE_FLASHINFER_SAMPLER=0 \
/data/miniforge3/envs/yuhui_aqlm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /data/models/Qwen3.8-27B-Mix-SELF_ATTN_LINEAR-MLP-NVFP4-1010-MTP \
  --served-model-name Qwen3.8-27B-AQLM \
  --host 127.0.0.1 \
  --port 8321 \
  --dtype float16 \
  --max-model-len 61440 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.65 \
  --language-model-only \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256]}' \
  --trust-remote-code 
