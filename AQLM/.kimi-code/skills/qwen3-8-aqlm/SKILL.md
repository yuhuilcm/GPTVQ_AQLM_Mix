---
name: qwen3-8-aqlm
description: Download ModelScope corpora, build and validate the Qwen3.8-27B 128x2048 calibration set, then run resumable AQLM layer-0 or full 64-layer 2x8 quantization in the yuhui_aqlm environment
type: prompt
whenToUse: When the user asks to prepare Qwen3.8 AQLM calibration data, download the ModelScope source files, validate calibration tokens, run the layer-0 trial, or quantize/resume the complete Qwen3.8-27B model
disableModelInvocation: false
arguments:
  - stage
---

# Qwen3.8-27B AQLM 数据与量化流程

请求阶段：`$stage`

根据用户最新请求选择阶段。若未提供阶段，只准备数据时使用 `prepare`，只做第 0 层使用 `layer0`，明确要求完整流程或完整模型时使用 `all`。不要因为用户只要求下载或整理数据而自动启动量化。

## 固定环境

- Conda 环境：`yuhui_aqlm`
- Python：`/data/miniforge3/envs/yuhui_aqlm/bin/python`
- 模型：`/data/models/Qwen3.8-27B`
- AQLM：`/data/yuhui/soft/AQLM`
- 数据：`/data/yuhui/dataset`
- 默认物理 GPU：`0,1,2,3`
- 量化输出：`/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/medium_quant_output`
- 量化日志：`/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/logs`

只能使用上述 Conda 环境运行 Python。除非用户明确更改，否则不要使用 4～7 号 GPU。启动量化前用 `nvidia-smi` 检查 0～3 号卡；不要终止其他进程。默认不运行 PPL，不启动 HF 导出或 vLLM 评估。

## 阶段与命令

Skill 脚本目录为 `${KIMI_SKILL_DIR}/scripts`。

### 下载原始数据

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh download
```

从 ModelScope 下载 5 个文件，约 0.912GB。已有文件的大小和 SHA-256 正确时直接跳过。下载先写入 `.part`，验证后才改为正式文件。不要覆盖哈希不符的已有文件。

### 准备和验证校准数据

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh prepare
```

该阶段自动完成：

1. 检查或下载原始文件；
2. 中文通用文本抽样 40 条；
3. 英文通用文本抽样 32 条；
4. Python 代码抽样 24 条；
5. 数学推理生成 16 条；
6. 中文指令生成 16 条；
7. 数学和指令应用 Qwen3.8 chat template；
8. 使用本地 Qwen3.8 tokenizer 生成 `[128, 2048]`、`torch.int64` Tensor；
9. 验证 128 条序列唯一、token 范围、来源数量、AQLM `get_loaders` 加载和 112/16 划分。

有效校准文件已存在时跳过重新抽样。输出为：

```text
/data/yuhui/dataset/calibration/qwen3_8_n128_s2048.pt
/data/yuhui/dataset/calibration/qwen3_8_n128_s2048_metadata.json
/data/yuhui/dataset/calibration/qwen3_8_n128_s2048_validation.json
```

完整数据处理规则、首次运行修正和实际验证结果见 `/data/yuhui/dataset/README.md`。完整处理源码随 Skill 保存在 `scripts/prepare_calibration.py`。

### 第 0 层正式参数试运行

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh layer0
```

使用 `2x8`、输入组大小 8、128×2048 校准数据、16 条验证、最多 10 轮码本优化和 3 轮层内微调，并设置 `--skip_eval`。当前实测约 8～9 分钟，峰值约 9.58GiB。

用后台 Bash 任务执行，设置 `disable_timeout=true`。结束后读取日志并确认：

- `Saving layer 0`；
- 无 Traceback/RuntimeError；
- `0.pth`、`args.pt`、`not_quantized_weights.pt` 存在；
- 第 0 层有 8 个 `QuantizedWeight`，无遗留目标 `nn.Linear`；
- `args.pt` 中 `max_layers=1`、`nsamples=128`、`model_seqlen=2048`、`val_size=16`。

有效 `0.pth` 已存在时脚本校验后跳过，不重复量化。

### 完整 64 层量化或断点恢复

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh full
```

断点恢复使用：

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh resume
```

二者使用相同输出目录、校准文件和参数。缺少第 0 层时先自动试运行；已有部分层时通过 `--resume` 继续；完整 64 层且配置正确时校验后跳过。

必须用后台 Bash 任务运行并设置 `disable_timeout=true`。当前按第 0 层估算完整量化约 9～12 小时。不要复用 `/data/yuhui/soft/AQLM/full_quant_output` 的旧 4×64 功能模型。

完成后确认：

- `0.pth` 至 `63.pth` 全部存在；
- `args.pt` 中 `max_layers=None`；
- GDN 层各 8 个 `QuantizedWeight`，全注意力层各 7 个；
- 无遗留目标 `nn.Linear`；
- 日志无 Traceback、NaN 或 Inf；
- 汇报总耗时、峰值显存和第 54、58、59 层 `out_loss`；
- 不把局部 MSE 或功能验证表述为精度达标。

### 只验证产物

验证完整 64 层：

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh verify 64
```

只验证第 0 层：

```bash
bash ${KIMI_SKILL_DIR}/scripts/quantize.sh verify 1
```

## `main.py` Tensor 验证集修复

量化脚本会检查以下修复。如果检查失败，先读取 `/data/yuhui/soft/AQLM/main.py`，在 `quantize_model` 的 `val_size > 0` 分支中保留 Tensor 样本的 `[1, 2048]` 形状：

```python
if isinstance(data, torch.Tensor):
    train_data = [data[i : i + 1] for i in train_ids]
    val_data = [data[i : i + 1] for i in val_ids]
else:
    train_data = [data[i] for i in train_ids]
    val_data = [data[i] for i in val_ids]
```

然后运行：

```bash
/data/miniforge3/envs/yuhui_aqlm/bin/python -m py_compile \
  /data/yuhui/soft/AQLM/main.py
```

不要通过取消验证集或改变校准数据来绕过该检查。

## 执行与汇报要求

- 长任务运行时报告任务 ID、日志路径和所用 GPU，不要虚构完成状态。
- 任务失败后先读取实际日志，修复本次流程相关原因再重跑。
- 不删除旧模型、用户数据或不明文件。
- 不将实验产物提交 Git；`experiments/` 应位于 AQLM `.gitignore` 中。
- 完成后汇报实际产物、形状/层数、校验结果、耗时、显存和日志路径。
- 默认跳过 PPL；只有用户明确要求时才增加评估。
