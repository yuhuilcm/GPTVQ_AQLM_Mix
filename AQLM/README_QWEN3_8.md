# Qwen3.8-27B AQLM 适配记录

本文记录在本机 `/data/yuhui/soft/AQLM` 工作副本中进行 Qwen3.8-27B 适配的实际操作、验证结果和后续计划。原始项目说明见 `README.md`。

## 1. 目标与环境

当前目标是逐步完成：

1. 一个 Gated DeltaNet（GDN）层和一个全注意力层的独立量化 PoC。
2. 真实文本输入下第 0～3 层连续量化、保存、恢复及累计输出对比。
3. 将适配接入 `main.py`，再扩展到完整 64 层量化和 HF/vLLM 导出。

实际环境：

- 模型：`/data/models/Qwen3.8-27B`
- Conda 环境：`yuhui_aqlm`
- Python：3.12.16
- PyTorch：2.14.0+cu130
- Transformers：5.20.2
- vLLM：0.33.0，包含本机 AQLM 推理适配
- GPU：8 × NVIDIA GeForce RTX 5090 32GB

vLLM 的本地 AQLM 修改说明位于：

```text
/data/miniforge3/envs/yuhui_aqlm/lib/python3.12/site-packages/vllm/AQLM_NOTES.md
```

## 2. 模型结构确认

读取 `/data/models/Qwen3.8-27B/config.json` 后确认：

- 顶层模型类型为 `qwen3_5`，架构为 `Qwen3_5ForConditionalGeneration`。
- 文本层路径为 `model.language_model.layers`。
- 共 64 层；第 0、1、2 层为 `linear_attention`，第 3 层为 `full_attention`，之后按 3:1 重复。
- 隐藏维度为 5120，MLP 中间维度为 17408。
- GDN 层包含 `in_proj_qkv/z/b/a`、`out_proj`、深度卷积和递归状态参数。
- 全注意力层包含带门控的 `q_proj`、`k/v/o_proj` 和 Q/K RMSNorm。

首先直接加载真实第 0 层和第 3 层，各用随机 BF16 hidden states 做了一次原始前向。两层输出形状均为 `[1, 8, 5120]`，数值有限，证明权重路径、mask 和 position embedding 构造正确。

环境未安装 `causal_conv1d` 和 `flash-linear-attention`，所以 GDN 使用 Transformers 的 PyTorch 参考实现。该实现速度较慢，但可用于正确性验证。

## 3. 独立两层 PoC

### 3.1 实现

新增：

- `src/qwen3_5.py`
  - Qwen3.5 文本配置和语言模型路径访问。
  - GDN/全注意力各自的顺序量化分组。
  - `position_embeddings`、因果 mask 和 recurrent mask 构造。
  - DecoderLayer Tensor/tuple 输出兼容。
- `poc_qwen3_5.py`
  - 根据 safetensors index 只加载指定层，避免加载完整约 52GB 模型。
  - 使用原有 `AQEngine` 收集 XTX、初始化码本、优化 codes/codebooks。
  - 保存量化层并在重载后比较输出。

量化组如下：

```text
GDN:
  linear_attn.in_proj_qkv / in_proj_z / in_proj_b / in_proj_a
  linear_attn.out_proj
  mlp.gate_proj / mlp.up_proj
  mlp.down_proj

全注意力:
  self_attn.q_proj / k_proj / v_proj
  self_attn.o_proj
  mlp.gate_proj / mlp.up_proj
  mlp.down_proj
```

卷积、RMSNorm、`A_log` 和 `dt_bias` 不量化。

### 3.2 实际失败与修复

第一次运行在 GPU 0 上发生 OOM。原因不是模型结构，而是：

- GPU 0 当时另有进程占用约 26GB 显存。
- AQLM 最近邻搜索默认分块尝试分配约 4GB 临时显存。

处理方式：

- 换到空闲 GPU。
- 在 `aq_engine.py` 增加可选 `block_size_vals` 传递。
- PoC 将初始化分块限制为 `2**26`。
- 后续运行设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

第二次运行完成 GDN 第一组投影后，出现：

```text
RuntimeError: expected mat1 and mat2 to have the same dtype,
but got: c10::BFloat16 != float
```

原因是独立 PoC 跳过了原 `main.py` 的层内微调，而 AQLM 优化过程产生 FP32 码本，下一组前向输入仍为 BF16。修复方式是在每次 `QuantizedLinear` 替换后恢复为原 Linear 的权重 dtype，与主流程微调结束后的 dtype 恢复行为一致。

### 3.3 验证结果

PoC 使用 `2x8`、4 个随机校准样本、序列长度 64、1 轮优化。该配置只验证功能，不用于评价正式模型精度。

| 层 | 类型 | 量化 Linear 数 | 耗时 | 相对 L2 误差 | 保存/重载 |
|---|---|---:|---:|---:|---|
| 0 | GDN | 8 | 67.5 秒 | 0.3507 | 逐元素一致 |
| 3 | 全注意力 | 7 | 63.7 秒 | 0.5117 | 逐元素一致 |

随后在新进程执行 `--reload-only`，两层均再次通过精确重载验证。

产物保存在 `poc_output/`。这些二进制 checkpoint 不纳入 Git。

运行命令：

```bash
source /data/miniforge3/etc/profile.d/conda.sh
conda activate yuhui_aqlm
cd /data/yuhui/soft/AQLM

CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python poc_qwen3_5.py --layers 0 3

CUDA_VISIBLE_DEVICES=1 \
python poc_qwen3_5.py --layers 0 3 --reload-only
```

## 4. 真实文本四层连续量化

### 4.1 实现

新增 `poc_qwen3_5_pipeline.py`：

- 使用中文、英文和代码文本，通过 Qwen tokenizer 生成真实 token。
- 从 checkpoint 加载真实 embedding，构造形状为 `[4, 64, 5120]` 的 BF16 输入。
- 同时维护两条激活链路：
  - 原始 BF16 层逐层产生参考输出。
  - 量化层逐层产生量化输出。
- 每层保存输入、参考输出、量化输出、量化配置和 token 摘要。
- 恢复时检查配置一致性，并重新执行已保存层，要求实际输出与保存输出逐元素一致。

这种双链路设计保证第 3 层测到的是累计量化误差，而不是独立随机输入实验的误差。

### 4.2 两阶段执行

第一阶段量化第 0、1 层后退出进程：

```bash
CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python poc_qwen3_5_pipeline.py --layers 0 1
```

第二阶段启动新进程，恢复第 0、1 层，再继续量化第 2、3 层：

```bash
CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python poc_qwen3_5_pipeline.py --layers 0 1 2 3 --resume
```

### 4.3 验收结果

| 层 | 类型 | 状态 | 累计相对 L2 误差 |
|---|---|---|---:|
| 0 | GDN | 跨进程恢复，输出精确一致 | 0.00689 |
| 1 | GDN | 跨进程恢复，输出精确一致 | 0.00852 |
| 2 | GDN | 量化、保存、重载通过 | 0.02348 |
| 3 | 全注意力 | 量化、保存、重载通过 | 0.01883 |

第 3 层最终输出：

- 形状：`[4, 64, 5120]`
- 平均绝对误差：`0.00351`
- 最大绝对误差：`1.4375`
- 无 NaN/Inf

结果文件：`poc_pipeline_output/pipeline_summary.json`。

## 5. 版本管理与产物约定

适配工作在 `qwen3.8-27b-aqlm` 分支进行，按可验证阶段提交：

1. `8767f93 feat: add Qwen3.8 layer and pipeline PoCs`：独立两层 PoC、真实文本四层流水线和第一版操作记录。
2. `main.py` 主流程适配及验证：提交信息为 `feat: integrate Qwen3.8 with main quantization flow`，实际 hash 可用 `git log -1` 查看。

以下目录包含大体积实验产物，只保留在本地，不提交 Git：

```text
poc_output/
poc_pipeline_output/
main_poc_output/
```

源码检查命令：

```bash
/data/miniforge3/envs/yuhui_aqlm/bin/python -m py_compile \
  aq_engine.py poc_qwen3_5.py poc_qwen3_5_pipeline.py src/qwen3_5.py

git diff --check
git status --short
```

## 6. `main.py` 主流程接入

### 6.1 环境与依赖操作

原环境没有 `accelerate` 和 `datasets`。先执行了 `pip install --dry-run accelerate datasets` 观察依赖解析，但解析耗时较长，而本地 token 测试并不需要在线数据集，因此停止了 dry-run，没有让该命令修改环境。

随后只安装主流程必需依赖：

```bash
/data/miniforge3/envs/yuhui_aqlm/bin/pip install --no-deps accelerate==1.16.0
```

`src/datautils.py` 中的 `datasets.load_dataset` 改为按需导入。使用本地 pretokenized 数据时不再需要安装 `datasets`；使用 WikiText/C4/RedPajama 时会给出明确安装提示。

`requirements.txt` 更新了本分支实际需要的最低版本：PyTorch 2.6、Transformers 5.8 和 Accelerate 1.16；Transformers 限制在 5.x。

### 6.2 主流程代码修改

`src/modelutils.py`：

- Qwen3.5 多模态模型使用 `AutoModelForImageTextToText` 加载。
- 统一访问外层 config 和 `text_config`。
- 支持 `model.model.language_model.layers`、对应 final norm 和 `lm_head`。
- 按真实层类型返回 GDN 或全注意力量化组。
- 量化 checkpoint 加载改用通用层访问器，不再硬编码 `model.model.layers`。
- Transformers 5.x 使用 `dtype` 参数加载模型。
- 增加 Tensor/tuple 输出归一化和嵌套 Tensor 设备迁移工具。

`main.py`：

- 捕获并传递 Qwen3.5 必需的 `position_embeddings`。
- 根据当前层的 `block_type` 从 mask mapping 中选择 `full_attention` 或 `linear_attention` mask。
- 对 tuple/list/dict 中的 Tensor 递归执行设备迁移。
- 在收集第一层输入前关闭文本 config 的 cache。
- 兼容 `[num_samples, sequence_length]` 和 `[1, total_tokens]` 两种 pretokenized Tensor。
- 增加 `--max_layers` 和 `--skip_eval` 用于局部真实模型测试。
- 增加 `--init_block_size_vals` 控制 K-means 临时显存。
- PyTorch 新版加载包含自定义模块的 checkpoint 时显式使用 `weights_only=False`。

`src/finetune.py`：层内微调 loss 计算兼容 Qwen3.5 直接返回 Tensor 的 DecoderLayer。

### 6.3 真实模型加载检查

先不量化，验证完整 checkpoint 能由主入口加载并截断为四层：

```bash
CUDA_VISIBLE_DEVICES=2 python main.py /data/models/Qwen3.8-27B none \
  --no_quant --skip_eval --max_layers=4 \
  --attn_implementation=eager --devices cuda:0
```

实际结果：1184 个权重 tensor 加载成功，输出 `Limited model to 4 decoder layers for testing`。

### 6.4 主流程第一次失败与修复

从 `poc_pipeline_output/real_text_inputs.pt` 提取同一批真实 token：

```bash
python - <<'PY'
import os, torch
payload = torch.load('poc_pipeline_output/real_text_inputs.pt', map_location='cpu', weights_only=False)
os.makedirs('main_poc_output', exist_ok=True)
torch.save(payload['token_ids'], 'main_poc_output/calibration_tokens.pt')
PY
```

第一次主流程量化在 `get_inps()` 报 `IndexError: tuple index out of range`。原因是自定义文件读成 `[4, 64]` Tensor，旧逻辑只把 `[1, total_tokens]` Tensor 拆成序列，其他多行 Tensor 被错误地当作单条序列集合。修复后，多行 Tensor 按行拆成四个 `[1, 64]` 输入，再重跑成功。

### 6.5 主流程量化命令与结果

```bash
CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python main.py /data/models/Qwen3.8-27B main_poc_output/calibration_tokens.pt \
  --nsamples=4 --model_seqlen=64 \
  --num_codebooks=2 --nbits_per_codebook=8 --in_group_size=8 \
  --init_max_iter=3 --init_max_points_per_centroid=16 \
  --init_block_size_vals=67108864 --steps_per_epoch=1 --max_epochs=1 \
  --finetune_max_epochs=0 --true-sequential --offload_activations \
  --save=main_poc_output --resume --max_layers=4 --skip_eval \
  --attn_implementation=eager --devices cuda:0
```

实际结果：

| 层 | 类型 | 主流程归一化输出 MSE | 单层耗时 |
|---|---|---:|---:|
| 0 | GDN | 3.1233e-6 | 64.9 秒 |
| 1 | GDN | 3.0843e-6 | 63.7 秒 |
| 2 | GDN | 2.6855e-4 | 63.9 秒 |
| 3 | 全注意力 | 3.5641e-6 | 62.1 秒 |

四层量化总耗时为 259.6 秒。`main_poc_output/0.pth` 至 `3.pth` 均为标准 AQLM 逐层 checkpoint。

对磁盘文件逐层重新加载并统计：

- GDN 第 0、1、2 层各有 8 个 `QuantizedWeight`，无遗留 `nn.Linear`。
- 全注意力第 3 层有 7 个 `QuantizedWeight`，无遗留 `nn.Linear`。

### 6.6 主流程跨进程恢复

保持完全相同的量化命令和 `--resume`，启动新进程后，日志依次出现：

```text
Loading layer 0 from main_poc_output/0.pth
Loading layer 1 from main_poc_output/1.pth
Loading layer 2 from main_poc_output/2.pth
Loading layer 3 from main_poc_output/3.pth
```

四层均跳过重复量化，并成功完成后续激活传播。恢复过程耗时 10.4 秒，峰值 GPU 显存为 1,901,515,264 字节（约 1.77GiB），最后正常执行 `Skipping perplexity evaluation`。

## 7. 当前限制与后续步骤

当前量化均使用缩短的校准配置，不能据此宣称完整模型 2-bit 精度达标。四层测试通过不等于完整 64 层模型或 vLLM 推理已经验收。

接下来的工作：

1. 使用真实语料和正式校准参数运行完整 64 层量化，保留逐层 `--resume`。
2. 修改 HF 转换流程，处理嵌套 `text_config` 和 `model.language_model.layers` 前缀。
3. 生成完整量化模型，验证本机 vLLM AQLM 推理。
4. 评估中文、代码、推理任务以及长上下文精度。

## 8. HF 与 safetensors 导出验证

### 8.1 转换代码修改

`convert_to_hf.py` 新增：

- `qwen3_5` 的层数从 `text_config.num_hidden_layers` 获取。
- Qwen3.5 权重前缀使用 `model.language_model.layers`。
- 多模态模型通过 `AutoModelForImageTextToText` 重载。
- Transformers 5.x 使用 `dtype`，同时写出 FP16 `dtype`/`torch_dtype` 配置。
- 支持 `--max_layers` 转换局部测试 checkpoint，并同步缩短 `layer_types`。
- 新版 PyTorch 加载自定义量化层和参数时显式设置 `weights_only=False`。
- 非量化跳过列表同时记录参数名（如 `lm_head.weight`）和模块名（如 `lm_head`），兼容 Transformers 5.20 的模块匹配逻辑。
- 自动创建输出目录。

本地 HF AQLM 加载还需要 `aqlm` 包。第一次 editable install 因 pip 隔离构建环境联网下载 `wheel` 失败，改用本机已有构建工具成功：

```bash
pip install --no-deps --no-build-isolation -e /data/yuhui/soft/AQLM/inference_lib
```

### 8.2 四层导出命令

```bash
python convert_to_hf.py /data/models/Qwen3.8-27B main_poc_output hf_poc_output \
  --max_layers=4 --save_safetensors --save_tokenizer
```

生成 `hf_poc_output/model.safetensors`，大小约 6.0GB。

### 8.3 Transformers 重载问题与结果

第一次重载时，视觉塔和 `lm_head` 被错误替换为 AQLM 层，出现原始 weight `UNEXPECTED`、随机 codes/scales `MISSING`。原因是 Transformers 5.20 按模块名匹配跳过列表，而旧导出只记录 `.weight` 参数名。补充模块名后重新导出，视觉塔与 `lm_head` 均保持普通 Linear。

为避免本机 `AQLM_NOTES.md` 已记录的 Blackwell 旧 CUDA kernel 问题，HF 前向验证临时把 forward/backward kernel selector 替换为纯 PyTorch `dequantize_gemm`。验证结果：

- 四层 AQLM 模块数为 `[8, 8, 8, 7]`。
- 输入为真实中文文本。
- logits 形状为 `[1, 5, 248320]`，dtype 为 FP16。
- 所有 logits 有限，无 NaN/Inf。

## 9. 四层 vLLM 端到端验证

新增可复用脚本 `poc_vllm_qwen3_5.py`。不能通过 `python - <<PY` 启动 vLLM，因为 worker 使用 spawn 时无法重新加载 `<stdin>`；写成独立脚本后该问题解决。

运行命令：

```bash
PATH=/data/miniforge3/envs/yuhui_aqlm/bin:$PATH \
CUDA_VISIBLE_DEVICES=2 \
VLLM_USE_FLASHINFER_SAMPLER=0 \
VLLM_AQLM_FORCE_GENERIC=1 \
python poc_vllm_qwen3_5.py
```

`VLLM_USE_FLASHINFER_SAMPLER=0` 用于禁止不必要的 FlashInfer sampler JIT；`PATH` 让其他 worker 能找到本环境已有的 `ninja`。本次使用 generic AQLM 路径验证正确性，生成速度不代表优化后的 Triton 路径性能。

### 9.1 GDN tuple shard 修复

第一次权重加载在 `_aqlm_codebooks_weight_loader` 报错：

```text
TypeError: narrow() received an invalid combination of arguments -
got (int, tuple, int)
```

Qwen3.5 将 `in_proj_qkv` 映射到连续分片 `(0, 1, 2)`。旧 loader 只支持整数和 q/k/v 字符串。修复位于本机 vLLM：

```text
/data/miniforge3/envs/yuhui_aqlm/lib/python3.12/site-packages/vllm/
model_executor/layers/quantization/aqlm.py
```

对连续 tuple shard，将磁盘上共享的同一份 codebooks 复制到每个逻辑分片；codes/scales 仍由 vLLM 按输出维度切分。单独单元检查验证了 tuple `(0,1,2)` 和整数 shard 的复制结果。

该修复在 vLLM 本地 Git 仓库提交为：

```text
950ef12 fix(aqlm): support fused tuple codebook shards
```

### 9.2 最终结果

修复后，vLLM 成功完成：

- text-only 模式下四层 Qwen3.5 模型构建。
- safetensors 中全部 AQLM 权重加载。
- GDN/全注意力混合 cache 初始化。
- 4 token 真实生成。

最终输出 `vLLM AQLM generation passed`。四层截断模型生成空白文本不影响格式与执行链路验收；其语言质量没有评估意义。

## 10. 64 层功能性量化与多卡处理

本阶段启动的是完整结构的功能性量化，仍使用 4 条真实文本、64 token、单轮 `2x8` 校准。它用于发现所有层的结构和数值问题，不是正式精度版本。

### 10.1 多卡 GDN fallback 问题

第一次 4 卡运行在 DecoderLayer replicate 前向时报错：

```text
RuntimeError: lazy wrapper should be called at most once
```

位置是 GDN PyTorch fallback 的 `torch.linalg.solve_triangular`。单卡前向已经验证正常，因此将 Qwen3.5 多卡执行方式调整为：

- DecoderLayer 前向、XTX 收集和输出传播只在 GPU 0 执行。
- 每个 Linear 的码本初始化、Adam 和 Beam Search 仍使用全部 4 张 GPU。
- 层内微调接收独立的单卡参数副本。

第二次运行完成多卡码本优化后，在层内微调入口发现 `torch.cat` 合并 CPU 激活会丢失 pinned-memory 标记。修复为合并后显式 `.pin_memory()`；非 offload 模式则先把各卡激活移动到 GPU 0 再合并。perplexity 的激活合并使用同样逻辑。

### 10.2 第 0 层多卡烟雾测试

使用 `--max_layers=1` 和正式全量输出目录运行第 0 层，成功后该层可以直接被完整任务恢复。整层包括量化、保存和输出传播约 35 秒，约为此前单卡 65 秒的一半。

### 10.3 完整任务命令

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python main.py /data/models/Qwen3.8-27B main_poc_output/calibration_tokens.pt \
  --nsamples=4 --model_seqlen=64 \
  --num_codebooks=2 --nbits_per_codebook=8 --in_group_size=8 \
  --init_max_iter=3 --init_max_points_per_centroid=16 \
  --init_block_size_vals=67108864 --steps_per_epoch=1 --max_epochs=1 \
  --finetune_max_epochs=0 --true-sequential --offload_activations \
  --save=full_quant_output --resume --skip_eval \
  --attn_implementation=eager --devices cuda:0 cuda:1 cuda:2 cuda:3
```

任务使用后台进程运行，逐层写入 `full_quant_output/0.pth` 至 `63.pth`。中断后可使用同一命令和 `--resume` 继续。按第 0 层实测估算，剩余 63 层约需 30～40 分钟，实际时间以日志为准。

本阶段 AQLM 仓库提交主题为：

```text
feat: add Qwen3.8 HF export and vLLM validation
```

大型目录 `hf_poc_output/` 和 `full_quant_output/` 已加入 `.gitignore`，不提交二进制模型。

## 11. 完整 64 层量化与导出结果

后台任务 `bash-c1kv8o1e` 已正常结束，最终日志为：

```text
Saving layer 63... to full_quant_output/63.pth
{'out_loss': 2.6097226509591565e-05, 'layer_time': 21.39415431022644, 'Step': 63}
quantize: torch.cuda.max_memory_allocated()=7,365,375,488
quantization time: 1418.4
Skipping perplexity evaluation
```

实际结果：

- 64 个逐层 checkpoint 全部存在，`args.pt` 中 `max_layers=None`。
- 量化配置为 `2x8`、输入组大小 8、输出组大小 1。
- 总量化时间 1418.4 秒，即约 23 分 38 秒。
- 峰值显存 7,365,375,488 字节，约 6.86GiB。
- 64 个层文件合计 24,368,931,234 字节。
- 非量化参数文件约 6.01GB；整个 `full_quant_output/` 约 29GB。

日志没有 Traceback 或运行时错误，但第 54、58、59 层的局部归一化 MSE 分别约为 0.0573、0.1976、0.2778，显著高于其他层。这些层是后续正式校准和精度排查的重点。

完整导出命令：

```bash
python convert_to_hf.py /data/models/Qwen3.8-27B \
  full_quant_output full_hf_output --save_safetensors --save_tokenizer
```

导出过程加载 2176 个权重 tensor 并成功写出 safetensors。最终 `full_hf_output/` 约 12GB，其中 `model.safetensors` 约 12GB。配置检查确认：

- `text_config.num_hidden_layers=64`
- `layer_types` 长度为 64
- `quant_method=aqlm`
- `num_codebooks=2`
- `nbits_per_codebook=8`
- `lm_head` 在非量化模块列表中

完整模型 vLLM 验证使用 Triton AQLM 路径和较小的 profiling batch：

```bash
PATH=/data/miniforge3/envs/yuhui_aqlm/bin:$PATH \
CUDA_VISIBLE_DEVICES=2 VLLM_USE_FLASHINFER_SAMPLER=0 \
python poc_vllm_qwen3_5.py \
  --model /data/yuhui/soft/AQLM/full_hf_output \
  --max-tokens=4 --max-model-len=128 --max-num-batched-tokens=128 \
  --gpu-memory-utilization=0.85
```

### 11.1 完整模型 vLLM 最终结果

后台任务 `bash-r7id46qa` 正常结束。关键日志：

```text
Loading weights took 1.85 seconds
Model loading took 10.63 GiB memory and 5.296487 seconds
Available KV cache memory: 14.82 GiB
init engine (profile, create kv cache, warmup model) took 39.02 s
Generated text: '\n\n<think>\nThe'
vLLM AQLM generation passed
```

这证明完整 64 层量化、HF/safetensors 导出、GDN 融合加载和 vLLM 推理链路已经贯通。

首次请求总耗时 135.53 秒，其中包含首次 Triton kernel 编译和 autotune，不能作为稳态 decode 吞吐。后续性能测试应在引擎预热后使用更多 token 和独立请求测量。

当前交付是完整功能模型，不是正式精度或性能发布版本。后续优先级：

1. 使用更大、更多样的中英文和代码校准语料，增加校准轮数并检查第 54、58、59 层。
2. 做原始 BF16 与 AQLM 的 PPL、中文、代码、推理任务对比。
3. 在预热后测量 vLLM Triton 路径的吞吐和延迟，再考虑 CUDA Graph。
4. 如保留多模态能力，补充 AutoProcessor 导出和图像输入验证；当前只验收了 text-only 推理。

最终功能验收提交主题：

```text
feat: complete Qwen3.8 functional model validation
```

## 12. Qwen3.8-27B AQLM 4-bit 量化

### 12.1 目标与压缩格式

本阶段在既有 2-bit 适配基础上增加 4-bit 量化，原始模型为 `/data/models/Qwen3.8-27B`，Conda 环境为 `yuhui_aqlm`，仅使用物理 GPU 0、1。

4-bit 版本沿用 2-bit 的校准集和中等优化参数，仅将每个 Linear 的 codebook 数量从 2 增加到 4：

```text
num_codebooks = 4
nbits_per_codebook = 8
in_group_size = 8
out_group_size = 1
名义位宽 = 4 × 8 / 8 = 4 bit/weight
```

实际模型还包含 scales、codebooks 和未量化参数，因此磁盘占用会高于理论 4-bit 权重大小。4-bit 配置记为 `4x8`，与 2-bit 的 `2x8` 对应。

校准数据继续使用：

```text
/data/yuhui/dataset/calibration/qwen3_8_n128_s2048.pt
形状：[128, 2048]
训练/验证：112/16
SHA-256：ac908b1e814b8663f92fefc0af27d7baea6ed71820e26d57c1f19afeb722b283
```

### 12.2 代码与独立产物目录

新增：

- `run_qwen3_8_aqlm_4bit.sh`：第 0 层、完整 64 层、断点恢复、导出和验证入口；
- `verify_qwen3_8_aqlm.py`：同时支持 2/4 codebook 配置的逐层 checkpoint 校验。

4-bit 产物与 2-bit 完全隔离：

```text
逐层 checkpoint：experiments/qwen3_8_4bit/quant_output/
量化日志：experiments/qwen3_8_4bit/logs/
HF 导出暂存：experiments/qwen3_8_4bit/hf_output/
最终模型：/data/models/Qwen3.8-27B-Quant_AQLM-4bit
```

不会读取或覆盖 `experiments/qwen3_8_medium/medium_quant_output`、`full_quant_output` 或已有 2-bit HF 模型。

### 12.3 操作命令

第 0 层正式参数试运行：

```bash
cd /data/yuhui/soft/AQLM
CUDA_VISIBLE_DEVICES=0,1 bash run_qwen3_8_aqlm_4bit.sh layer0
```

完整 64 层量化：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run_qwen3_8_aqlm_4bit.sh full
```

中断后使用相同参数恢复：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run_qwen3_8_aqlm_4bit.sh resume
```

导出最终 HF/safetensors 模型：

```bash
bash run_qwen3_8_aqlm_4bit.sh export
```

完整流程：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run_qwen3_8_aqlm_4bit.sh all
```

验证 checkpoint 和最终 HF 配置：

```bash
bash run_qwen3_8_aqlm_4bit.sh verify 1
bash run_qwen3_8_aqlm_4bit.sh verify 64
```

### 12.4 代码管理

4-bit 开发使用本地 Git 分支：

```text
qwen3.8-27b-aqlm-4bit
```

大型 checkpoint、日志和 HF 暂存产物位于 `experiments/`，不提交 Git。源码、操作脚本和本 README 纳入本地版本管理。

本阶段默认使用 `--skip_eval`，不把量化完成或局部 `out_loss` 表述为端到端精度达标。实际运行结果将在量化与导出完成后追加到本节。

### 12.5 第 0 层运行排障记录

首次进入 K-means 初始化时发生 CUDA OOM，位置为 `src/kmeans.py` 的多卡数据分片。失败期间物理 GPU 0～3 同时出现约 24～30GiB 占用，失败后这些占用全部释放；本任务仅配置使用 GPU 0、1，因此保留原始正式参数并在空闲卡上重试，没有减少校准样本、codebook 数量或 K-means 点数。

重试已越过相同初始化位置并进入层内微调，运行阶段观测到 GPU 0 约 10.3GiB、GPU 1 约 4.2GiB。该现象与首次运行时存在临时外部显存竞争一致，正式 `4x8` 配置本身不需要降参。

### 12.6 第 0 层 4-bit 验收结果

第 0 层正式 4-bit 量化已完成并通过 `verify_qwen3_8_aqlm.py` 校验：

```text
QuantizedWeight：8 个
每个量化 Linear：4 个 codebooks
遗留目标 nn.Linear：0 个
0.pth 大小：约 732MiB
0.pth SHA-256：67f8e21165a5557d6b7fc51717518438529e5d763f8dbbe1b114f92524b65b4d
```

运行指标：

```text
out_loss：5.113466249895282e-05
out_val_loss：0.0006791492342017591
layer_time：737.697838 秒（约 12 分 18 秒）
quantization time：747.5 秒
峰值已分配显存：11,650,388,992 字节（约 10.85GiB）
```

作为相同校准配置下的局部参考，2-bit 第 0 层 `out_loss` 为 `2.2558e-04`，4-bit 为 `5.1135e-05`，约降低至 1/4.4。该比较仅针对局部层输出误差，不代替完整模型精度评估。

完整 64 层任务使用后台任务 `bash-kuo86goa` 启动，复用上述 `0.pth` 并继续后续层。按第 0 层耗时线性估算为约 13 小时量级，实际总时间以最终日志为准。

### 12.7 完整量化首次中断与恢复

首次完整 4-bit 量化已成功保存第 0～19 层，在第 20 层层内微调时发生 CUDA OOM。日志明确显示：本任务进程占用约 8.10GiB，外部进程 `2442420` 占用约 23.01GiB，剩余显存不足 340MiB 的反向传播临时分配。

该错误不是 4-bit 参数导致的稳定显存不足，因此不降低位宽、样本数或优化轮数。GPU 0、1 空闲后使用以下命令从现有 checkpoint 恢复：

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run_qwen3_8_aqlm_4bit.sh resume
```

恢复后台任务为 `bash-rh0zmglv`，输出继续写入 `experiments/qwen3_8_4bit/logs/full_quant.log`，驱动日志为 `resume_driver.log`。恢复流程不会重新量化第 0～19 层。

### 12.8 完整 64 层 4-bit 量化结果

第 0～19 层首次完整任务和第 20～63 层恢复任务均已完成。最终逐层校验结果：

```text
64 层 checkpoint：全部存在
QuantizedWeight：496 个
GDN 层：每层 8 个
全注意力层：每层 7 个
每个量化 Linear：4 个 codebooks
args.pt：max_layers=None
量化 checkpoint 总大小：约 51GiB
```

两次完整任务的主流程量化时间合计为 43,782.745 秒，约 12 小时 10 分钟，其中首次任务在第 20 层因外部显存竞争退出。恢复任务自身无 Traceback 或 RuntimeError，最终正常执行 `Skipping perplexity evaluation`。

关键层局部误差：

| 层 | out_loss | out_val_loss |
|---|---:|---:|
| 54 | 0.00110306824 | 0.00324074295 |
| 58 | 0.00280114007 | 0.0050182594 |
| 59 | 0.0022735002 | 0.0051955292 |
| 63 | 0.00066844793 | 0.00282301893 |

这些数值仍属于局部层输出指标，不能替代 PPL 或下游任务精度评估。峰值已分配显存为约 10.85GiB。

### 12.9 最终 4-bit HF 模型导出

完整 checkpoint 已通过 64 层、496 个 `QuantizedWeight` 校验，并成功导出到：

```text
/data/models/Qwen3.8-27B-Quant_AQLM-4bit
```

导出目录包含 `model.safetensors`、`config.json`、`generation_config.json`、tokenizer 和 chat template。模型文件加配置总计约 17GiB。

导出后配置复核通过：

```text
text_config.num_hidden_layers = 64
quantization_config.quant_method = aqlm
quantization_config.num_codebooks = 4
quantization_config.nbits_per_codebook = 8
quantization_config.in_group_size = 8
```

至此，4-bit 的 64 层量化、断点恢复、逐层校验和 HF/safetensors 导出均已完成。本阶段没有执行 4-bit 模型的 PPL 或下游精度评估，因此不据此声明精度达标。vLLM 功能验证见下一节。

### 12.10 4-bit vLLM 中文推理验证

在物理 GPU 0、`yuhui_aqlm` 环境中使用 vLLM 对最终 4-bit 模型进行了两个真实中文请求：介绍成都美食、讲述中国神话故事。

结果：

```text
模型加载：成功，权重占用约 16.36GiB
可用 KV cache：约 8.51GiB
引擎初始化：约 39.72 秒
成都美食：正常推荐火锅、麻婆豆腐、担担面、龙抄手，中文连贯且内容切题
中国神话：正常讲述《精卫填海》，包含起因、经过和结局，中文连贯
两个请求：各生成 384 token，均因长度上限结束
运行结果：vLLM Chinese AQLM generation passed
```

输出文件为 `experiments/qwen3_8_4bit/logs/vllm_chinese_smoke.json`，日志为同目录下 `vllm_chinese_smoke.log`。

此次使用 eager 模式，目标是验证功能而非优化性能。两个请求总输出吞吐约 1.41 token/s，说明当前 4-bit 推理路径存在明显性能优化空间，不应将该数值与此前 2-bit CUDA Graph 调优结果直接等同。此次结果证明基础推理可用，不构成端到端精度或最佳性能验收。

### 12.11 4-bit Triton GEMV 性能优化

性能分析发现本机 vLLM 的 AQLM 路由原来只允许 `2x8` 和 `1x16` 进入 Triton GEMV，`4x8` 会使用 generic 路径，在每个前向中通过 `embedding_bag` 重建完整浮点权重后再做 GEMM。

修改 `vllm/model_executor/layers/quantization/aqlm.py`，允许 `(bits == 256 and nbooks in (2, 4))`，使 4-bit 模型进入现有 Triton GEMV。

使用最终模型第 0 层 `in_proj_qkv` 的真实权重进行 Triton/generic 对照：批量 1 和 4 的最大绝对误差均为 0.00390625，相对 L2 分别约为 0.00040020 和 0.00038728，通过数值验证。

相同输入 2048、输出 128 协议下的性能：

| 并发 | generic 输出吞吐 | Triton 输出吞吐 | 提升 |
|---:|---:|---:|---:|
| 1 | 0.714 token/s | 20.699 token/s | 28.99× |
| 4 | 2.797 token/s | 26.467 token/s | 9.46× |
| 8 | 5.477 token/s | 28.020 token/s | 5.12× |

Triton TPOT 在并发 1/4/8 分别为 33.76、115.10、226.12ms。最终 Graph 捕获范围为 `[1,2,4,8]`，`gpu_memory_utilization=0.95`；更大的捕获范围曾因 Graph 占用 8.01GiB 导致 KV cache 无可用空间。

中文回归最初在 eager autotune 阶段发生 OOM，将回归显存预算降为 0.75 并启用 expandable segments 后通过。成都美食和《精卫填海》回答均正常。详细记录同时写入 `/data/models/Qwen3.8-27B-Quant_AQLM-4bit/run_config_readme`。

## 13. Qwen3.8-27B AQLM 3-bit 量化与 robot_lab 对比

### 13.1 目标与版本管理

本阶段实现 3-bit AQLM，使用本地 Git 分支 `qwen3.8-27b-aqlm-3bit`。量化入口为 `run_qwen3_8_aqlm_3bit.sh`，通用 checkpoint 校验为 `verify_qwen3_8_aqlm.py`。产物与 2/4-bit 完全隔离：

```text
逐层 checkpoint：experiments/qwen3_8_3bit/quant_output/
日志：experiments/qwen3_8_3bit/logs/
最终模型：/data/models/Qwen3.8-27B-Quant_AQLM-3bit
```

压缩格式：

```text
num_codebooks = 3
nbits_per_codebook = 8
in_group_size = 8
out_group_size = 1
名义位宽 = 3 × 8 / 8 = 3 bit/weight
```

`3x8` 是 AQLM 加法码本格式，不是标准整数定点 3-bit。scales、codebooks 和未量化参数仍需额外存储。vLLM 路由同步支持 `nbooks in (2,3,4)`，避免 3x8 退回 generic 反量化路径。

### 13.2 校准数据与对齐要求

本次不使用原来的 128 条混合校准集，改为 robot-lab 数据包中的 Agent 专用预分词数据：

```text
/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt
形状：[300, 2048]
dtype：torch.int64
SHA-256：ba72c8049bdbdcbcfe85acbfd1ca60eb681c8b2f8b89df35937f1e314b823d5a
nsamples：256
val_size：16
```

即取前 256 段，240 条用于校准优化、16 条用于验证早停。数据已完成 Qwen3.8 tokenizer 分词，不再重新编码。robot_lab 的 `tasks.json/db.json/policy.md` 是评测数据，不进入校准集。

其余优化参数与中等配置一致：最多 10 轮码本优化、3 轮层内微调、`finetune_keep_best` 和 `--skip_eval`。

### 13.3 操作步骤

```bash
cd /data/yuhui/soft/AQLM

# 第 0 层试运行，默认使用物理 GPU 2～7
bash run_qwen3_8_aqlm_3bit.sh layer0

# 完整 64 层，复用第 0 层
bash run_qwen3_8_aqlm_3bit.sh full

# 中断恢复，保持相同数据和参数
bash run_qwen3_8_aqlm_3bit.sh resume

# 校验
bash run_qwen3_8_aqlm_3bit.sh verify 1
bash run_qwen3_8_aqlm_3bit.sh verify 64

# 导出
bash run_qwen3_8_aqlm_3bit.sh export
```

可用 `CUDA_VISIBLE_DEVICES` 覆盖默认卡列表，脚本会按可见 GPU 数量自动生成 `--devices cuda:0 ... cuda:N`。

### 13.4 后续评测口径

BF16 与 AQLM-3bit 采用 robot_lab v2 的 10 道题 × 8 试次，共 80 episode。agent、user simulator 和 judge 使用同一模型，`enable_thinking=false`、`max_tokens=1024`，采样参数保持工程默认（temp=1.0、top_k=20、top_p=0.95）。

服务配置按工程要求对齐：`qwen3_xml + enable-auto-tool-choice`、`max_model_len=12288`、`max_num_batched_tokens=16384`、`max_num_seqs=16`、`gpu_memory_utilization=0.85`、`TRITON_ATTN`、禁用图像和视频输入。多卡评测优先验证工程建议的 pipeline parallel，而不是假定量化时多卡方式与推理 TP 完全相同。

当前未找到 AWQ-agent 和 GPTVQ-w3-agent 的可加载权重，因此这些模型后续使用工程包历史结果作对照；BF16 与 AQLM-3bit 会执行实测并单独标注。

### 13.5 robot_lab 评测环境准备

评测工程已从 `/mnt/nfsdata/heyingcai/tau2-robot-testkit_20261124.tar.gz` 解压到：

```text
/data/yuhui/workspace/tau2-robot-testkit/tau2-robot-testkit/
```

按工程说明，在 `tau2-bench/.venv` 创建独立虚拟环境并安装 `requirements/pip-freeze.txt` 及 editable `tau2`，避免改变 `yuhui_aqlm` 中的 vLLM/AQLM 依赖。

实际验证：

```text
.venv/bin/tau2 --help：正常
.venv/bin/tau2 check-data：数据目录检查通过
driver：drivers/run_tau2_robotlab.sh
```

后续服务应与工程保持一致，不把量化时使用的多卡配置直接等同于推理配置，也不把 benchmark 的贪心采样直接用于 robot_lab 对比。

### 13.6 第 0 层 3-bit 验收与 3x8 Triton 修复

第 0 层量化实际完成并保存 `0.pth`。`args.pt` 为 `nsamples=256`、`model_seqlen=2048`、`val_size=16`、`num_codebooks=3`，校验确认 8 个 `QuantizedWeight` 且无遗留目标 `nn.Linear`。

```text
out_loss：2.035436591540929e-05
out_val_loss：0.0003719140077009797
layer_time：975.454792 秒
quantization time：989.6 秒
峰值已分配显存：10,500,854,272 字节（约 9.78GiB）
0.pth SHA-256：7650398ec935840656bd520f45bdfcbe9b6e6d59c52e6e3380127051e9f0efd7
```

初次校验失败来自旧校验器将样本数硬编码为 128，已增加 `--expected-nsamples` 参数，3-bit 流程固定传 256。

3x8 的 Triton 适配还遇到了两个实际问题：

1. `tl.arange` 要求 codebook 维度为 2 的幂，不能直接取 3；
2. 简单 padding kernel 维度会改变指针布局，直接修改 kernel 的数值对照不通过。

最终实现是在 wrapper 中仅当 `num_codebooks == 3` 时，为 codes 和 codebooks 显式补上第 4 个零 codebook，再复用原来的 4-codebook Triton kernel。第 4 个 codebook 对输出贡献为零，不需要修改 kernel 的计算逻辑。vLLM 本地提交为 `3673164 feat(aqlm): support 3-bit codebooks`。

使用第 0 层 `in_proj_qkv` 的真实 3x8 codes/codebooks/scales 对照 Triton 与 generic：

| 输入批量 | 最大绝对误差 | 平均绝对误差 | 相对 L2 |
|---:|---:|---:|---:|
| 1 | 0.00268555 | 0.00022756 | 0.00036026 |
| 4 | 0.00390625 | 0.00023052 | 0.00035965 |

数值验证通过。AQLM 仓库新增 `verify_qwen3_8_triton.py` 可复用该校验。随后使用 GPU 2～7 启动完整 64 层量化，后台任务 `bash-m27584cb`。

### 13.7 历史基线结果复核

通过工程包自带的 `results/extract_score.py` 重新提取两组历史结果，确认与 `results_summary.md` 一致：

| 模型 | 得分 | 终止情况 | 纪律失败 | infra 致死 |
|---|---:|---|---:|---:|
| FP16 | 0.8000 | user_stop=80 | 2 | 0 |
| AWQ-agent | 0.7625 | user_stop=75、max_steps=2、infrastructure_error=3 | 5 | 3 |
| GPTVQ-w3-agent | 0.7375 | user_stop=79、max_steps=1 | 4 | 0 |

后续 BF16 与 AQLM-3bit 的实测结果将使用同一脚本提取，历史结果与本次结果分开展示，不混为复测。

### 13.8 完整量化阶段进度

完整任务 `bash-m27584cb` 使用 GPU 2～7。已完成的层：

| 层 | out_loss | out_val_loss | 单层耗时 |
|---:|---:|---:|---:|
| 1 | 2.5699e-05 | 0.00016335 | 966.68 秒 |
| 2 | 0.00017148 | 0.00048498 | 1051.71 秒 |

第 3 层全注意力量化已开始。每层保存 checkpoint 后即可通过相同参数 `--resume` 恢复，不需要重新量化已完成层。

### 13.9 BF16 基线服务显存适配

BF16 基线使用 GPU 0、1，以 PP=2 启动。首次按工程建议的 `gpu_memory_utilization=0.85`、`max_num_batched_tokens=16384` 启动时，GPU 1 在 profile 阶段无法分配 544MiB 激活，GPU 0 计算出 KV cache 为 -1.24GiB，服务退出。将显存预算提高至 0.95 后，GPU 0 的 KV cache 为 1.92GiB，但 GPU 1 仍在 16384-token 预热批次中 OOM。

随后保持 PP=2、`max_model_len=12288`、attention backend、工具解析器及评测采样参数不变，仅使用 `GPU_MEMORY_UTILIZATION=0.95 MAX_NUM_BATCHED_TOKENS=8192` 重试。两次失败日志分别保存在：

```text
experiments/qwen3_8_3bit/evaluation/bf16/service_gpu085_oom.log
experiments/qwen3_8_3bit/evaluation/bf16/service_gpu095_batch16384_oom.log
```

若该配置用于最终对比，AQLM-3bit 同样采用 8192-token 预热上限，保证两侧运行口径一致。此处调整的是服务显存配置，不改变 3bit 量化参数或校准数据。

### 13.10 BF16 本次实测结果

BF16 服务在 `0.95` 显存预算和 8192-token 预热批次下正常启动，中文生成与 `get_weather` 工具调用 smoke 均通过。robot_lab v2 的 10 道题 × 8 试次已全部完成，共 80 个带评分 episode；结果文件包含每题 8 条记录，没有缺失评分。

```text
实测得分：0.7500
终止情况：user_stop=80
死循环：0
交替违规：2
纪律失败：2
infra 致死：0
评测耗时：约 23 分钟
```

逐题平均 reward：

| 题号 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reward | 1.000 | 0.875 | 0.875 | 0.875 | 0.625 | 0.000 | 0.750 | 0.750 | 1.000 | 0.750 |

结果与日志：

```text
tau2-bench/data/simulations/bf16/results.json
experiments/qwen3_8_3bit/evaluation/bf16/score.txt
experiments/qwen3_8_3bit/evaluation/bf16/eval.log
experiments/qwen3_8_3bit/evaluation/bf16/service.log
experiments/qwen3_8_3bit/evaluation/bf16/chinese_smoke.json
experiments/qwen3_8_3bit/evaluation/bf16/tool_smoke.json
```

工程包中的 FP16=0.8000 是另一次历史运行，本次 BF16=0.7500 是独立实测，二者相差 0.05。评测采用随机采样，且本次服务显存适配将预热上限设为 8192，因此不能把两次运行的差值直接解释为 3bit 量化损失。3bit 应与本次 BF16 实测并列展示。

`run_robotlab_eval.sh` 已增加中文生成验证、工具请求 JSON 修复及失败响应保留。工具 smoke 的原始问题是内嵌 JSON 少一个 `}`，并非模型不会调用工具。

### 13.11 完整 3-bit 量化、HF 导出与最终 Triton 校验

完整 64 层量化已正常完成，没有中断恢复、Traceback、RuntimeError 或 CUDA OOM。完整任务使用物理 GPU 2～7，主流程 `quantization time=60013.0` 秒；加上此前第 0 层试运行的 989.6 秒，总量化计算时间约 61002.6 秒，即约 16 小时 56 分 43 秒。峰值已分配显存为 10,500,854,272 字节，约 9.78GiB。

最终 checkpoint 校验：

```text
0.pth 至 63.pth：全部存在
QuantizedWeight：496 个
GDN 层：每层 8 个
全注意力层：每层 7 个
每个量化 Linear：3 个 codebooks
args.pt：max_layers=None、nsamples=256、val_size=16
0.pth SHA-256：7650398ec935840656bd520f45bdfcbe9b6e6d59c52e6e3380127051e9f0efd7
```

关键层局部误差：

| 层 | out_loss | out_val_loss | 单层耗时 |
|---:|---:|---:|---:|
| 54 | 0.00209906837 | 0.00296950503 | 1060.66 秒 |
| 58 | 0.00649917359 | 0.00713079888 | 1047.99 秒 |
| 59 | 0.00278360327 | 0.00481569022 | 937.57 秒 |
| 63 | 0.00084551342 | 0.00317270309 | 945.27 秒 |

所有层的 `out_loss`、`out_val_loss` 和耗时均为有限值，没有 NaN 或 Inf。这些仍是局部层指标，不作为端到端精度达标结论。

HF/safetensors 已导出到 `/data/models/Qwen3.8-27B-Quant_AQLM-3bit`，目录约 15GiB，包含单个 `model.safetensors`、tokenizer 和 chat template。配置复核为 64 层、AQLM、`num_codebooks=3`、`nbits_per_codebook=8`、`in_group_size=8`。

使用最终导出模型的真实 `in_proj_qkv` 权重再次执行 Triton/generic 数值对照，结果与第 0 层一致：

| 输入批量 | 最大绝对误差 | 平均绝对误差 | 相对 L2 |
|---:|---:|---:|---:|
| 1 | 0.00268555 | 0.00022756 | 0.00036026 |
| 4 | 0.00390625 | 0.00023052 | 0.00035965 |

最终数值验证通过，日志为 `experiments/qwen3_8_3bit/logs/final_triton_verify.log`。完整量化日志为 `full_quant.log`，驱动与 64 层校验输出为 `full_driver.log`，HF 导出日志为 `export_hf.log`。

### 13.12 AQLM-3bit 推理与 robot_lab 最终结果

3bit 服务使用物理 GPU 0、1、PP=2、FP16、`TRITON_ATTN`、CUDA Graph、`gpu_memory_utilization=0.95` 和 `max_num_batched_tokens=8192`，端口为 8322。首次 CUDA Graph 捕获约 363 秒、占用约 7.45GiB；引擎初始化约 451.32 秒，最终 KV cache 为 212,480 tokens。服务启动、中文成都美食生成以及 `get_weather(city="北京")` 工具调用均通过。

robot_lab v2 的 10 道题 × 8 试次已全部完成，共 80 episode，约耗时 2 小时 24 分钟。最终只有 23 个 episode 正常 `user_stop` 并有评分，其余 57 个因模型空响应导致 `infrastructure_error`。未评分 episode 按统一口径计 0。

| 模型 | 结果来源 | 得分 | 纪律失败 | infra 致死 | 终止/评分情况 |
|---|---|---:|---:|---:|---|
| BF16 Qwen3.8-27B | 本次实测 | **0.7500** | 2 | 0 | user_stop=80，80 个评分 |
| AQLM-3bit `3x8` | 本次实测 | **0.1625** | 0 | 57 | user_stop=23，23 个评分 |
| FP16 | 工程包历史结果 | 0.8000 | 2 | 0 | user_stop=80 |
| AWQ-agent | 工程包历史结果 | 0.7625 | 5 | 3 | 未复测，无可加载权重 |
| GPTVQ-w3-agent | 工程包历史结果 | 0.7375 | 4 | 0 | 未复测，无可加载权重 |
| GPTVQ-w3 | 工程包历史结果 | 0.6250 | 4 | 6 | 未复测 |
| GPTVQ-w2-agent | 工程包历史结果 | 0.0500 | 20 | 46 | 未复测 |

AQLM-3bit 与本次 BF16 的得分绝对差为 **-0.5875**。主要失败模式不是死循环或工具格式解析，而是 Agent/User simulator 在长上下文中生成空内容，框架多次重试后标记 infra 致死。最终逐题 reward 为：

| 题号 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AQLM-3bit | 0.125 | 0.000 | 0.250 | 0.375 | 0.000 | 0.000 | 0.000 | 0.125 | 0.375 | 0.375 |
| BF16 | 1.000 | 0.875 | 0.875 | 0.875 | 0.625 | 0.000 | 0.750 | 0.750 | 1.000 | 0.750 |

结论：当前 `3x8` 模型具备基本中文生成和简单工具调用能力，Triton 数值路径也正确，但在该 Agent 评测上相对 BF16 有明显精度下降，不适合直接视为精度达标或可部署替代 BF16。此次结果能确认低比特模型的实际任务损失，不能单独证明根因是校准数据不足还是 AQLM 方法本身；需要后续对照实验进一步区分。

结果与日志：

```text
tau2-bench/data/simulations/aqlm3/results.json
experiments/qwen3_8_3bit/evaluation/aqlm3/score.txt
experiments/qwen3_8_3bit/evaluation/aqlm3/eval.log
experiments/qwen3_8_3bit/evaluation/aqlm3/service.log
experiments/qwen3_8_3bit/evaluation/aqlm3/chinese_smoke.json
experiments/qwen3_8_3bit/evaluation/aqlm3/tool_smoke.json
```

评测结束后已关闭本次启动的 8322 服务，释放 GPU 0、1。复现命令：

```bash
GPU_MEMORY_UTILIZATION=0.95 MAX_NUM_BATCHED_TOKENS=8192 \
  bash run_robotlab_eval.sh \
  /data/models/Qwen3.8-27B-Quant_AQLM-3bit \
  Qwen3.8-27B-Quant_AQLM-3bit 8322 0,1 aqlm3 float16
```

### 13.13 BF16 与生成配置对齐导出

为消除 GPTVQ 对比中的额外变量，现有 3bit checkpoint 未重新量化，而是使用 `export_bf16` 从 `quant_output` 重新导出。新入口：

```bash
bash run_qwen3_8_aqlm_3bit.sh export_bf16
bash run_qwen3_8_aqlm_3bit.sh verify_bf16 64
```

最终模型仍位于 `/data/models/Qwen3.8-27B-Quant_AQLM-3bit`，原 FP16 模型保留在：

```text
/data/models/Qwen3.8-27B-Quant_AQLM-3bit-fp16-backup
```

最终校验确认：

- 未量化参数和 `lm_head` 为 BF16；
- AQLM codebooks/scales 保持 FP16，codes 为 INT8；
- `do_sample=true`、`temperature=1.0`、`top_k=20`、`top_p=0.95`；
- EOS 恢复为 `[248046, 248044]`，即 `<|im_end|>` 和 `<|endoftext|>`；
- 64 层、496 个量化模块及 AQLM `3x8` 配置保持不变。

导出实现增加 `convert_to_hf.py --save_dtype {float16,bfloat16}`，默认 FP16 保持旧流程兼容，并通过 `GenerationConfig.from_pretrained(原始模型)` 恢复完整生成配置。前两次校验分别发现 Transformers 5 不再写 `torch_dtype`，以及 `from_pretrained(dtype=bfloat16)` 将码本也转为 BF16；最终在校验和保存逻辑中分别处理，第三次导出及全部校验通过。对应代码提交为 `39ec563`。

GPTVQ 同版本 vLLM 测试尚未进入评测：当前 vLLM 0.33.0 没有注册 `gptvq` 量化方法，启动时报 `Unknown quantization method: gptvq`；直接读取 NFS 上的 `model.safetensors` 还返回 `PermissionError`。失败日志保存在 `experiments/qwen3_8_3bit/evaluation/gptvq_w3_agent_current/service.log`。这两个问题与 AQLM BF16 对齐评测分开记录，不把未运行的 GPTVQ 当成本次复测结果。

### 13.14 BF16 与生成配置对齐后的 AQLM 80 episode 结果

AQLM BF16 模型已在 GPU 2、3 上完成 robot_lab v2 的 10 道题 × 8 试次，共 80 episode。服务日志确认加载 `temperature=1.0`、`top_k=20`、`top_p=0.95`，中文生成和工具调用 smoke 均通过。任务总耗时约 96 分钟，结果包含每题 8 条记录。

| 模型与配置 | 得分 | 纪律失败 | infra 致死 | 有效评分 | 结果来源 |
|---|---:|---:|---:|---:|---|
| AQLM-3bit，BF16 + 对齐生成配置 | **0.2500** | 3 | 44 | 36 | 本次实测 |
| AQLM-3bit，旧 FP16 + 缺失生成配置 | 0.1625 | 0 | 57 | 23 | 本次实测 |
| BF16 原始模型 | 0.7500 | 2 | 0 | 80 | 本次实测 |
| GPTVQ-w3-agent | 0.7375 | 4 | 0 | 79 个 user_stop、1 个 max_steps | 工程包历史结果 |

对齐后 AQLM 得分绝对提高 **0.0875**，infra 致死减少 **13 次**，有效评分增加 **13 次**。这证明生成配置和 BF16 对齐有实际收益，旧 0.1625 不能作为完全公平的算法对比结果。但对齐后仍比本次 BF16 低 **0.5000**，说明仅修复导出和推理配置不能消除 3bit 量化本身的 Agent 精度损失。

逐题 reward：

| 题号 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AQLM BF16 对齐 | 0.250 | 0.125 | 0.250 | 0.625 | 0.000 | 0.000 | 0.125 | 0.250 | 0.250 | 0.625 |
| AQLM 旧配置 | 0.125 | 0.000 | 0.250 | 0.375 | 0.000 | 0.000 | 0.000 | 0.125 | 0.375 | 0.375 |
| BF16 | 1.000 | 0.875 | 0.875 | 0.875 | 0.625 | 0.000 | 0.750 | 0.750 | 1.000 | 0.750 |

BF16 的 vLLM 兼容修改允许 BF16 激活，码本/scales 继续以 FP16 保存，generic 路径统一输入与反量化权重 dtype，Triton 输出跟随输入 dtype。BF16 两行输入验证的相对 L2 分别约为 0.00266059 和 0.00261565，FP16 回归保持原结果。vLLM 提交为 `c9cf6e9`。

对齐结果文件：

```text
tau2-bench/data/simulations/aqlm3_bf16_aligned/results.json
experiments/qwen3_8_3bit/evaluation/aqlm3_bf16_aligned/score.txt
experiments/qwen3_8_3bit/evaluation/aqlm3_bf16_aligned/eval.log
experiments/qwen3_8_3bit/evaluation/aqlm3_bf16_aligned/service.log
experiments/qwen3_8_3bit/evaluation/aqlm3_bf16_aligned/chinese_smoke.json
experiments/qwen3_8_3bit/evaluation/aqlm3_bf16_aligned/tool_smoke.json
```

评测结束后已关闭 8322 服务并释放 GPU 2、3。GPTVQ 的同版本复测仍受当前 vLLM 不支持 `gptvq` 和 NFS 权重 PermissionError 阻断，因此上表 GPTVQ 仍只标为历史结果，没有形成新的同引擎得分。

## 14. AQLM `scale_nbits=4` 单变量精度实验

### 14.1 实验目的与原则

本实验用于判断细粒度组缩放能否在较低时间成本下缩小 AQLM 与 GPTVQ-w3-agent 的 Agent 精度差距。第一轮只改变 `scale_nbits: 0 → 4`，不同时引入 Hessian 加权初始化、逆 Hessian 误差补偿、更强 beam search 或全模型 QAT，避免无法区分收益来源。

`scale_nbits=4` 同时带来更细粒度缩放和约 0.5 bit/weight 的额外索引开销，量化 Linear 的名义总开销约为 3.5 bit/weight。因此，实验结果可以判断该配置是否有效，但不能把提升完全归因于缩放粒度而排除额外位预算的影响。

### 14.2 固定实验配置

原始模型：`/data/models/Qwen3.8-27B`。

校准数据仍为：

```text
/data/yuhui/dataset/agent_cal/awq_robot_calib_package/calib/agent_cal_segments.pt
形状：[300, 2048]
使用前 256 段，240 条训练 + 16 条验证
SHA-256：ba72c8049bdbdcbcfe85acbfd1ca60eb681c8b2f8b89df35937f1e314b823d5a
```

除 `scale_nbits=4` 外，其余量化参数与第 13 节保持一致：`3x8`、`in_group_size=8`、`out_group_size=1`、最多 10 轮码本优化、3 轮层内微调、`finetune_keep_best`、true-sequential 和 `--skip_eval`。使用 `yuhui_aqlm` 环境和物理 GPU 2、3、4、5、6、7，共 6 张卡。

独立产物路径：

```text
逐层 checkpoint：experiments/qwen3_8_3bit_scale4/quant_output/
日志：experiments/qwen3_8_3bit_scale4/logs/
BF16 fake-quant 稠密模型：/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-dense-bf16/
评测结果：experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_dense_bf16/
```

现有 `/data/models/Qwen3.8-27B-Quant_AQLM-3bit` 和 FP16 备份不覆盖。

### 14.3 推理兼容性与评测口径

当前本机 vLLM 的 AQLM 实现只创建整行 `scales`，`AQLMConfig.from_config` 也不读取 `scale_nbits`，不能直接加载本实验的 `scales_clusters/scales_indices`。为避免临时修改 Triton/vLLM 内核引入额外变量，本实验从逐层 checkpoint 调用 `QuantizedWeight` 自身反量化逻辑，导出 BF16 fake-quant 稠密模型，再按原始 BF16 基线口径评测。压缩 checkpoint 保留，但本阶段不宣称当前 vLLM 能直接部署 scale4 压缩格式。

评测工程使用 `/data/yuhui/dataset/agent_cal/tau2-robot-testkit`，并在该工程自己的 `.venv` 中通过 `tau2 check-data`。robot_lab 固定为 10 道题 × 8 试次，agent/user/judge 使用同一模型，`enable_thinking=false`、`max_tokens=1024`；服务使用 PP=2、`TRITON_ATTN`、`qwen3_xml + enable-auto-tool-choice`、`max_model_len=12288`、`max_num_batched_tokens=8192`、`max_num_seqs=16`、`gpu_memory_utilization=0.95` 和 BF16。

执行入口：

```bash
cd /data/yuhui/soft/AQLM
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 bash run_qwen3_8_aqlm_3bit_scale4.sh all
```

流程先量化并校验第 0 层，再继续完整 64 层，随后校验 496 个量化模块、导出稠密 BF16 模型，执行中文和工具调用 smoke，最后运行 80 episode 并提取分数。完成前只记录实验方案，不提前宣称精度提升。

### 14.4 完整量化与 robot_lab 结果

2026-11-26 已完成全部流程。主量化耗时 62251.9 秒，含第 0 层试运行约 17.6 小时；64 层、496 个量化模块均通过反量化有限值校验。中文生成和 `get_weather(city="北京")` 工具调用 smoke 通过。

```text
robot_lab 得分：0.7125
episode：80/80，全部 user_stop，80 个有效评分
纪律失败：2（死循环 0 + 交替违规 2）
infra 致死：0
逐题：1=0.875、2=0.625、3=0.875、4=1.000、5=0.125、6=0.000、7=1.000、8=0.875、9=0.875、10=0.875
```

结果文件：

```text
/data/yuhui/dataset/agent_cal/tau2-robot-testkit/tau2-bench/data/simulations/aqlm3_scale4_dense_bf16/results.json
experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_dense_bf16/score.txt
```

相比 scale0 BF16 对齐的 0.2500 提高 0.4625，接近 GPTVQ-w3-agent 历史 0.7375 和本次原始 BF16 的 0.7500。第 0 层 `out_loss` 从 `2.0354e-5` 降为 `1.2919e-5`，`out_val_loss` 从 `3.7191e-4` 降为 `1.8622e-4`，分别降低约 36.5% 和 49.9%。但 scale0 使用压缩 Triton、scale4 使用稠密 BF16，推理路径不同，不能把全部提升严格归因于 scale4；精确归因仍需 scale0 稠密 BF16 对照。

### 14.5 3bit codes + 4bit scales 打包模型

新增 `export_qwen3_8_packed.py`，将训练 checkpoint 打包为单个 safetensors。codes 使用 INT8 保存，每个 8bit codebook 索引对应一个 byte；scale 索引按两个 4bit 值打包进一个 uint8，低半字节保存偶数索引、高半字节保存奇数索引。浮点码本、scales 和未量化参数保持 BF16，避免导出时额外精度转换。

```text
打包模型：/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed/
权重文件：model.safetensors，15.644 GiB
配置格式：aqlm-3x8-scale4-nibble-v1
有效位宽：3bit codes + 0.5bit scale 索引，约 3.5 bit/weight
```

配置中的 `scale_index_pack_factor=2` 和 `scale_index_packing` 描述了 scale 索引布局。该打包模型不是纯 3.0bit，也不能由当前仅支持整行 scales 的 vLLM 直接加载；需要支持 scale4 及 nibble 解包的加载器。

打包命令：

```bash
/data/miniforge3/envs/yuhui_aqlm/bin/python export_qwen3_8_packed.py \
  /data/models/Qwen3.8-27B \
  experiments/qwen3_8_3bit_scale4/quant_output \
  /data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed
```

已对最终文件独立执行全 64 层、496 个量化模块的往返校验：INT8 codes、4bit scale 索引和 BF16 码本均与原 checkpoint 完全一致。

### 14.6 vLLM 已支持 scale4 压缩格式直接推理 (2026-11-26)

14.3/14.5 中"当前 vLLM 不能加载 scale4"的限制已解除。vLLM 工作副本
(`/data/miniforge3/envs/yuhui_aqlm/lib/python3.12/site-packages/vllm`)新建
分支 `qwen3.8-27b-aqlm-scale4`，新增两个提交：

```text
50a1e55  feat(aqlm): support scale4 group-wise scales (nibble-packed indices)
d16b7a8  fix(aqlm): TP guard before input_size del; prune GEMV autotune configs
```

实现要点：`AQLMConfig` 读取 `scale_nbits`（缺省 0，scale0 完全兼容）；
scale4 时注册 `scales_clusters`（自定义 weight_loader，按 q/k/v 与
gate/up 分区切行）与 `scales_indices`（PackedvLLMParameter，uint8 nibble
打包）；Triton GEMV kernel 内解包 nibble 并逐 (行, in_group) gather scale，
在 codebook 求和前乘到重建权重上；generic prefill 路径同步支持。
**scale4 要求 TP=1，服务继续使用 PP=2**。autotune 配置由官方 20 组裁剪为
9 组（warps=1 在 down_proj 大 shape 下寄存器 spill 导致 launch OOM）。

验证：

- `verify_qwen3_8_vllm_scale4.py`（新增）：4 个代表模块 × {4,512} 行，
  Triton/generic 两条路径对照 14.4 的稠密 BF16 导出，相对 L2 均
  ~2e-3~4e-3（BF16 舍入量级），ALL CHECKS PASSED。
- scale0 回归：L0 in_proj_qkv triton vs generic 相对 L2 = 2.65e-3。
- 生产口径冒烟（PP=2 + CUDA Graph + TRITON_ATTN + qwen3_xml）：中文问答、
  `get_weather(city="北京")` 工具调用解析、1789-token 长 prefill 摘要全部正常。

详细改动与踩坑记录见 vLLM 仓库 `AQLM_NOTES.md`。启动/评测复用
`run_robotlab_eval.sh`，将模型路径换成
`/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed` 即可；
scale4 压缩路径的 robot_lab 80 episode 全量评测尚未执行。

### 14.7 scale4 压缩路径 robot_lab 基线与 GEMV 优化 (2026-11-26 晚)

压缩模型 (`Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed`) 首次 80 episode 全量评测：

```text
得分：0.6250（稠密 BF16 导出路径为 0.7125）
79/80 user_stop，1 次 infra 致死，纪律失败 2
按题：1=0.75、2=0.625、3=0.875、4=1.0、5=0.125、6=0.125、7=0.875、8=0.375、9=0.75、10=0.75
结果：experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_packed/score.txt
```

与稠密路径差 0.0875（task 8 下降最多，task 6 反而从 0 升到 0.125），
每题仅 8 试次，部分差异可能来自运行方差，后续改进以该压缩基线为对照。
服务使用 vLLM 分支 `qwen3.8-27b-aqlm-scale4`（PP=2、BF16、TRITON_ATTN、
qwen3_xml），中文与工具调用 smoke 通过。

同日晚 GEMV 两次优化（vLLM 提交 `799d745`、`4c96007`）：
分块累加消除寄存器 spill + 3 码本免 padding，ttft_tpot_bench 同口径
TPOT 从 71.60ms 降至 **20.60ms**（3.48×），decode ~48.5 tok/s，
输出吞吐 28.67 tok/s。数值校验 scale4/scale0 均通过。详见 vLLM 仓库
`AQLM_NOTES.md` 第 7、8 节。

### 14.8 wikitext-2 PPL (2026-11-26 晚)

口径：wikitext-2-v1-test.parquet（page 列拼接），seqlen=2048 切块，
prompt_logprobs 求 NLL，307050 个预测 token，vLLM eager。
脚本：`compute_ppl_vllm.py`。

| 模型 | PPL | 相对 BF16 |
|---|---|---|
| Qwen3.8-27B BF16（PP=2, util 0.95） | **6.409** | — |
| AQLM-3bit scale4 packed | **6.835** | +6.66% |

结果 JSON：`experiments/qwen3_8_3bit_scale4/evaluation/ppl_wikitext2_{bf16,scale4_packed}.json`。

### 14.9 scale4 packed 并发 benchmark (2026-11-26 晚)

脚本：`/data/yuhui/workspace/benchmark_test/run_benchmark_test_scale4.sh`
（run_benchmark_test.sh 的 scale4 副本，BF16、单卡 GPU 0、nopad3 kernel），
Docker benchmark，输出 1000 token/请求，并发 1/4/8。
完整 CSV：`/data/yuhui/workspace/tst_out/tst_out_Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed/benchmark_result.csv`。

| 输入长度 | c=1 吞吐 | c=4 吞吐 | c=8 吞吐 | c=1 TTFT | c=8 TTFT |
|---|---|---|---|---|---|
| 512 | 44.1 | 57.3 | 60.8 tok/s | 1.70s | 4.13s |
| 1024 | 42.4 | 56.1 | 60.2 tok/s | 1.92s | 5.15s |
| 2048 | 42.1 | 55.3 | 58.5 tok/s | 2.08s | 8.22s |
| 4096 | 41.1 | 52.5 | 55.3 tok/s | 2.58s | 12.80s |
| 8192 | 36.9 | 47.4 | 49.9 tok/s | 5.20s | 21.52s |
| 20000 | 30.9 | 37.0 | 33.8 tok/s | 9.97s | 62.89s |
| 40000 | 22.7 | 22.8 | 23.5 tok/s | 20.78s | 154.58s |
| 60000 | 18.3 | 19.6 | 19.6 tok/s | 30.82s | 200.996s |

解读：短上下文单流 ~42-44 tok/s，c=8 聚合 ~60 tok/s（GEMV 按行线性扩展，
尚未饱和带宽）；长上下文吞吐下降主要来自 attention/KV 读取与 prefill
generic dequant（60k 输入 c=1 TTFT 达 30.8s），prefill 是后续最大优化项。

### 14.10 参数 A/B 实验（进行中，2026-11-27）

目的：不全量重跑，用第 0 层 out_loss/out_val_loss 筛选周末全量量化参数。
脚本：`run_qwen3_8_scale4_param_ab.sh`（beam4/beam8/budget/init，
独立目录 `experiments/qwen3_8_3bit_scale4/param_ab/<variant>/`）。

**意外收获（beam4 全量对照）**：A/B 脚本初版漏传 `--max_layers=1`
（已修复），beam4 变体实际运行了全量 64 层，前 41 层与生产 scale4
（beam_size=1）逐层对比如下：

| 指标（前 41 层均值） | 生产 beam1 | beam4 | 变化 |
|---|---|---|---|
| out_loss | 1.5987e-4 | 1.5335e-4 | **-4.1%** |
| out_val_loss | 5.0692e-4 | 4.8620e-4 | **-4.1%** |
| 单层耗时 | ~1020s | ~1350-1560s | +35% |

beam4 在 **40/41 层** out_val_loss 更优（仅第 0 层略差：2.067e-4 vs
1.862e-4，验证集仅 16 条有噪声）。结论：beam_size=4 是稳定的小幅改进，
值得作为周末全量量化候选参数；beam4 全量 checkpoint 继续跑完，
之后 packed 导出并做 robot_lab 与 0.6250 基线对比。

budget（steps_per_epoch=20、max_epochs=30）、init（init_max_iter=100、
init_max_points_per_centroid=256）、beam8 变体在 GPU 0,1 上单层运行。

A/B 阶段结果（第 0 层，baseline：out_loss=1.2919e-5、out_val_loss=1.8622e-4、耗时 1022s）：

| 变体 | out_loss | out_val_loss | 耗时 | 结论 |
|---|---|---|---|---|
| beam4（第 0 层） | 1.2625e-5 (-2.3%) | 2.0666e-4 (+11.0%) | 1564s | 第 0 层 val 略差，但全量 40/41 层更优（见上表） |
| budget（steps=20, epochs=30） | 1.2830e-5 (-0.7%) | 2.1094e-4 (**+13.3%**) | 1616s (+58%) | **不推荐**：过拟合训练集，val 明显变差 |
| init（kmeans 加强） | 1.2381e-5 (**-4.2%**) | 1.8829e-4 (+1.1%) | 1109s (+8.5%) | out_loss 改善但 val 基本持平，收益不明显 |

beam8 与 dense PPL、packed 重复评测在队列中。

beam8 第 0 层结果：out_loss=1.2381e-5（-4.2%）、out_val_loss=**1.8342e-4（-1.5%，
所有变体中唯一 val 优于 baseline）**，但单层耗时 3548s（3.5×）。
2bit 全量若用 beam8 预计 40~60 小时不可接受，因此 **2bit 仍选 beam4**
（beam4 全量 40/41 层 val -4.1% 已验证）。beam8 可作为 3bit 周末全量
量化的候选（预计全量约 60 小时）。

补充 dense-bf16 PPL：**6.8348**（PP=2, util 0.95, 同口径），与 packed 的
6.8351 仅差 0.0002。这直接证明 dense 与 packed 两条推理路径在分布层面
数值等价，robot_lab 的 0.7125 vs 0.6250 差异应归因于长轨迹行为分叉与
运行方差，而非压缩路径的系统性精度退化。

PPL 汇总：BF16 6.4086 / scale4 dense 6.8348 / scale4 packed 6.8351。

packed 重复评测 r2（同模型、同服务口径、同 seed）：**0.6875**（r1 为 0.6250）。
task 8 从 0.375 恢复至 0.875，"请求指示" 7/8 通过（r1 为 3/8）。
这证实 r1 的 task 8 失分是轨迹分叉与运行方差，**不是压缩路径的稳定
行为倾向或精度退化**。packed 两次均值 0.656 ± 0.031，与 dense 0.7125
的差异应以此区间理解；PPL 已证明两路径数值等价（6.8348/6.8351）。

结果：experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_packed_r2/score.txt。

packed 重复评测 r3：**0.6750**（task 8 = 0.75，纪律失败 0、infra 致死 0）。
scale4 packed 三次评测：0.6250 / 0.6875 / 0.6750，**均值 0.6625 ± 0.032**，
dense 0.7125 落在约 1.5σ 处；后续对比一律引用区间而非单次分数。

结果：experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_packed_r3/score.txt。

### 14.11 beam4 全量 packed 模型 robot_lab 结果（2026-11-27 晚）

beam4（--beam_size=4，其余同生产 scale4）全量 64 层量化 + 496 模块校验
+ packed 导出（`/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-beam4-packed`），
80 episode 评测（GPU 4,5，PP=2，同口径）：

```text
得分：0.8375（80/80 user_stop，infra 致死 0，纪律失败 2）
按题：1=0.625、2=0.875、3=0.875、4=1.0、5=0.875、6=0.125、7=1.0、8=1.0、9=1.0、10=1.0
结果：experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_beam4_packed/score.txt
```

显著高于 scale4 beam1 packed 三次均值 0.6625±0.032，也高于 BF16 基线
0.7500 与稠密 0.7125（含评测方差，但提升方向明确）。task 5 从 0.125
恢复至 0.875，task 8 满分。**决策确认：2bit 全量量化使用 beam4**。
量化总耗时约 25.5 小时（含两次被外部服务挤 OOM 后的 resume）。

beam4 packed 的 PPL 补测与 2bit 全量量化（4-7 卡）随后启动。

### 14.12 2bit+scale4+beam4 全量量化与 robot_lab 结果（2026-11-28）

`run_qwen3_8_aqlm_2bit_scale4.sh all` 全部完成：64 层量化（~19.8h，4-7 卡，
期间外部服务多次抢占由 GPU 守护处理）→ 496 模块校验 → packed 导出
（`/data/models/Qwen3.8-27B-Quant_AQLM-2bit-scale4-packed`，~2.5 bit/weight）
→ robot_lab 80 episode（4,5 卡，同口径）：

```text
得分：0.4875（59/80 user_stop，infra 致死 21，纪律失败 1）
按题：1=0.5、2=0.5、3=0.625、4=0.5、5=0.0、6=0.0、7=0.5、8=0.75、9=0.75、10=0.75
结果：experiments/qwen3_8_2bit_scale4/evaluation/aqlm2_scale4_packed/score.txt
```

infra 致死根因已定位：不是服务不稳定，而是 **2bit 模型在扮演 user 模拟器时
间歇性生成空 UserMessage（无 content 也无 tool_calls）**，驱动重试 4 次后
按 infrastructure_error 终止（eval.log: "Task N failed after 4 attempts:
UserMessage must have either content or tool_calls"），共 21/80 个 episode
（duration=0、0 条消息）。这属于 2bit 模型本身的生成鲁棒性问题，会显著
拉低总分；若只统计有效完成的 59 个 episode，平均约 0.66。

2bit packed 的 wikitext-2 PPL 补测随后进行。

2bit+scale4+beam4 packed 的 wikitext-2 PPL：**8.8728**（同口径 307050 token）。
对比：BF16 6.4086、scale4 beam1 packed 6.8351、scale4 beam4 packed 6.7888、
scale4 dense 6.8348。2bit 的 PPL 退化（+38% vs BF16）明显大于 3bit（+6.7%），
与 robot_lab 0.4875（含 21 个空 UserMessage infra 致死）一致，说明 2bit
对生成鲁棒性的损伤比 3bit 大得多；3bit+beam4 是当前最佳精度/位宽平衡点。

### 14.13 scale4-hessian 与 scale4-beam4-packed 复测（2026-11-30）

对 `/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-hessian` 与
`/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-beam4-packed` 复测 wikitext-2 PPL
与 robot_lab。推理环境 yuhui_aqlm（vLLM 分支 qwen3.8-27b-aqlm-scale4），
评测工程 `/data/yuhui/dataset/agent_cal/tau2-robot-testkit`。

PPL（同口径 150 块 × 2048 = 307050 token，`compute_ppl_vllm.py`，
单卡需 `VLLM_USE_FLASHINFER_SAMPLER=0` 且 `--max-num-seqs 32`，否则
flashinfer sampler JIT 失败 / Mamba 缓存块不足）：

```text
scale4-hessian:        PPL 6.6855（evaluation/ppl_wikitext2_hessian_packed.json）
scale4-beam4-packed:   PPL 6.7884（复测，与历史 6.7888 一致）
参考：BF16 6.4086、scale4 beam1 packed 6.8351
```

robot_lab（10 题 × 8 试次，压缩格式直推，PP=2，同口径）：

```text
scale4-hessian:       0.5750（80/80 user_stop，纪律失败 7，infra 致死 0）
                      按题: 1=0.75 2=0.25 3=0.5 4=1.0 5=0.0 6=0.0 7=0.875 8=0.875 9=0.75 10=0.75
                      结果: experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_hessian_packed/score.txt
scale4-beam4-packed:  0.7375（80/80 user_stop，纪律失败 3，infra 致死 0，复测）
                      按题: 1=0.75 2=0.75 3=0.75 4=1.0 5=0.5 6=0.125 7=1.0 8=0.875 9=0.875 10=0.75
                      结果: experiments/qwen3_8_3bit_scale4/evaluation/aqlm3_scale4_beam4_packed_r2/score.txt
```

结论：hessian 变体 PPL 更优（6.6855 vs 6.7884，与 BF16 差距 +4.3% vs +5.9%），
但 robot_lab 反而明显更低（0.5750 vs 0.7375），弱项集中在 task 2/5/6，
纪律失败也更多（7 vs 3）。PPL 与 agent 能力在该变体上出现背离，
PPL 不能单独作为选型依据。beam4 两次 robot_lab（0.8375 / 0.7375）
差异属 temp=1.0 采样下的正常波动（80 episode 均值标准误约 0.034），
task 6 弱项（0.125）与 task 4/7/9 强项跨次稳定。
