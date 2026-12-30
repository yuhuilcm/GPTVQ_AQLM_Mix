---
name: qwen3-8-aqlm-3bit
description: Quantize Qwen3.8-27B to AQLM 3x8 using the Agent-specialized 256x2048 calibration set, verify checkpoints and Triton numerics, export HF, and run aligned robot_lab evaluation with historical baselines
type: prompt
whenToUse: When the user asks for 3-bit AQLM quantization of Qwen3.8-27B, 3x8 Triton support, resume/export, or BF16/AQLM-3bit robot_lab comparison
disableModelInvocation: false
arguments:
  - stage
---

# Qwen3.8-27B AQLM 3x8 量化与评测

请求阶段：`$stage`

阶段可为 `layer0`、`full`、`resume`、`export`、`eval`、`all`。不要仅因用户询问配置而自动启动长时间量化。

## 固定路径与参数

```text
Conda：yuhui_aqlm
Python：/data/miniforge3/envs/yuhui_aqlm/bin/python
AQLM：/data/yuhui/soft/AQLM
原始模型：/data/models/Qwen3.8-27B
最终模型：/data/models/Qwen3.8-27B-Quant_AQLM-3bit
Git 分支：qwen3.8-27b-aqlm-3bit
checkpoint：/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit/quant_output
日志：/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit/logs
```

校准数据：

```text
/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt
形状：[300, 2048]
dtype：torch.int64
使用：前 256 段，240 条优化 + 16 条验证
SHA-256：ba72c8049bdbdcbcfe85acbfd1ca60eb681c8b2f8b89df35937f1e314b823d5a
```

量化格式：

```text
num_codebooks = 3
nbits_per_codebook = 8
in_group_size = 8
out_group_size = 1
名义位宽：3 × 8 / 8 = 3 bit/weight
```

这是 AQLM 加法码本 3bit，不是整数定点 3bit。不要重新 tokenize，也不要把 robot_lab 的 tasks/db/policy 加入校准集。

## 执行步骤

### 第 0 层

```bash
cd /data/yuhui/soft/AQLM
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 bash run_qwen3_8_aqlm_3bit.sh layer0
```

完成日志必须包含 `Saving layer 0`，随后确认 8 个量化模块和 `num_codebooks=3`。

### 完整 64 层或恢复

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 bash run_qwen3_8_aqlm_3bit.sh full
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 bash run_qwen3_8_aqlm_3bit.sh resume
```

使用后台 Bash 并设置 `disable_timeout=true`。不得覆盖其他任务或强行终止显存占用进程。恢复时保持数据与参数完全一致。

### 导出与校验

```bash
bash run_qwen3_8_aqlm_3bit.sh export
bash run_qwen3_8_aqlm_3bit.sh verify 1
bash run_qwen3_8_aqlm_3bit.sh verify 64
```

最终应有 64 层和 496 个量化模块：48 个 GDN 层 × 8、16 个全注意力层 × 7。

### Triton 数值验证

先准备单层 HF 文件，再运行：

```bash
CUDA_VISIBLE_DEVICES=2 \
  /data/miniforge3/envs/yuhui_aqlm/bin/python \
  verify_qwen3_8_triton.py <单层HF model.safetensors路径>
```

要求有限输出、相对 L2 < 0.001。当前 3x8 通过 padding 第 4 个零 codebook 复用 Triton kernel；本地 vLLM 修复提交为 `3673164`。

## robot_lab 对齐评测

评测环境：

```text
/data/yuhui/workspace/tau2-robot-testkit/tau2-robot-testkit/tau2-bench/.venv
```

启动并执行：

```bash
bash run_robotlab_eval.sh <模型路径> <服务名> <端口> <GPU列表> <结果目录> <dtype>
```

BF16 示例：

```bash
GPU_MEMORY_UTILIZATION=0.95 MAX_NUM_BATCHED_TOKENS=8192 \
  bash run_robotlab_eval.sh /data/models/Qwen3.8-27B Qwen3.8-27B 8015 0,1 bf16 bfloat16
```

AQLM-3bit BF16 对齐示例：

```bash
GPU_MEMORY_UTILIZATION=0.95 MAX_NUM_BATCHED_TOKENS=8192 \
  bash run_robotlab_eval.sh /data/models/Qwen3.8-27B-Quant_AQLM-3bit Qwen3.8-27B-Quant_AQLM-3bit 8322 2,3 aqlm3_bf16_aligned bfloat16
```

评测脚本固定以下口径：

- 10 道题 × 8 试次 = 80 episode；
- agent/user/judge 使用同一模型；
- `enable_thinking=false`、`max_tokens=1024`；
- 采样保持工程 generation_config，不强制 temperature=0；
- `qwen3_xml + enable-auto-tool-choice`；
- `max_model_len=12288`、`max_num_batched_tokens=8192`、`max_num_seqs=16`；
- `TRITON_ATTN`、PP 多卡、image/video=0。

BF16 在 16384-token 预热批次下实测 OOM，因此两侧统一使用 8192；这只调整服务显存配置，不改变最大上下文。先执行中文和工具调用 smoke，再运行 80 episode。若服务启动失败或 `output partitions` 出错，不要擅自改成 TP，应先记录实际原因并验证工程建议的 PP。

## 基线标注

GPTVQ 权重已定位于 `/mnt/nfsdata/heyingcai/qwen3.8-27b-gptvq-w3-agent-vqexport`，但当前 vLLM 不支持 `gptvq` 且 NFS 权重读取有 PermissionError，因此不得写成“本次复测”。对比表中使用工程包历史结果并明确标注：

```text
AQLM-3bit BF16对齐：0.2500（本次实测，纪律失败3，infra致死44，36个评分）
AQLM-3bit 旧FP16配置：0.1625（本次实测，纪律失败0，infra致死57，23个评分）
BF16：0.7500（本次实测，80 episode，纪律失败2，infra致死0）
FP16：0.8000（历史）
AWQ-agent：0.7625（历史）
GPTVQ-w3-agent：0.7375（历史）
GPTVQ-w3：0.6250（历史）
GPTVQ-w2-agent：0.0500（历史）
```

BF16 和生成配置对齐使 AQLM 得分提高 0.0875、infra 致死减少 13 次，但相对 BF16 仍低 0.5000。基础中文和工具调用虽通过，仍不能宣称 Agent 精度达标。历史结果不得写成“本次复测”；新结果必须来自完整 `results.json`，不要只根据少量生成推断精度。

## 记录与版本管理

- 量化脚本：`run_qwen3_8_aqlm_3bit.sh`
- checkpoint 校验：`verify_qwen3_8_aqlm.py`
- Triton 校验：`verify_qwen3_8_triton.py`
- robot_lab：`run_robotlab_eval.sh`
- 总记录：`README_QWEN3_8.md`

大型 checkpoint、HF 模型和日志不提交 Git；脚本、README 和 Skill 保留本地提交。未完成的阶段必须明确标为进行中，不能宣称精度达标。
