# GPTVQ 原版与 Hessian-only 研究版本

本目录整理了两种可独立运行的 GPTVQ 入口：官方风格原版和 Hessian-only 修改版。两者共享模型加载、数据处理和导出工具；VQ/GPTQ 主实现仍分别使用独立文件，原版运行不会启用 Hessian-only 的距离权重。

## 目录与文件

| 文件 | 用途 |
|---|---|
| `llama.py`、`gptq.py`、`vq_quant.py` | GPTVQ 原版入口及 VQ/GPTQ 实现 |
| `llama_hessian.py`、`gptq_hessian.py`、`vq_quant_hessian.py` | Hessian-only 修改版入口及实现 |
| `vq_export.py` | 保存 VQ 码本、索引和缩放信息，并提供权重重建函数 |
| `check_vq_export.py` | 检查 sidecar 重建结果是否与保存的稠密 HF 权重一致 |
| `run_gptvq_original.sh` | 原版启动脚本，参数在脚本顶部直接修改 |
| `run_gptvq_hessian.sh` | Hessian-only 启动脚本，包含训练与索引两阶段的权重参数 |
| `README.md`、`README_HESSIAN.md` | 上游代码说明及 Hessian 修改记录 |
| `README_EN.md` | 本文档的英文版 |

原版运行：`python llama.py ...`。Hessian-only 运行：`python llama_hessian.py ...`。除 Hessian-only 相关指标参数外，两边应使用相同量化参数做公平对比。

## 保存内容

量化后传入 `--output-dir DIR`，会在同一目录保存两种产物：

1. **Hugging Face 稠密 checkpoint**：`model.save_pretrained()` 保存 VQ 查表并经过 GPTQ 补偿后的稠密浮点权重，另保存 tokenizer。可直接用 `AutoModelForCausalLM.from_pretrained(DIR)` 加载来测 PPL 或下游任务。权重文件仍是稠密 FP16/BF16/FP32 格式，文件大小和推理显存不是 VQ 压缩后的大小。
2. **VQ 查表 sidecar**：`vq_model.pt` 保存每个量化线性层的 codebook、整数索引和可选 scaling；`vq_manifest.json` 保存模型与量化参数摘要。索引使用可容纳码本大小的整数类型。

目前 sidecar 是研究用的查表数据格式，不是 Hugging Face 模型格式，也没有配套的高性能 VQ 推理 kernel。它用于留存/检查实际的码本与索引，并支持重建稠密权重。若设置 `--svd-rank`，仍会保存 HF 稠密 checkpoint，但跳过 sidecar 导出。

## 环境与数据

使用 GPTVQ 上游仓库对应的 Python/PyTorch/Transformers/datasets 环境。模型参数接受 Hugging Face 模型名或本地 checkpoint 路径；校准和 PPL 默认使用 `wikitext2`。若数据集缓存不可访问，先按上游 `datautils.py` 的方式配置本地数据缓存。运行设备可用 `CUDA_VISIBLE_DEVICES` 指定。

## 运行原版

推荐先用启动脚本运行。编辑 `run_gptvq_original.sh` 顶部的 `MODEL_PATH`、`GPU_ID` 和量化参数，然后执行：

```bash
cd /path/to/gptvq_hessian
bash ./run_gptvq_original.sh
```

脚本默认使用 Llama-2-7B 本地路径、WikiText-2、128 条校准样本、二维 VQ、`wbits=2`、`groupsize=2048`、`columns-per-group=256` 和 100 次 K-means 迭代。模型与 VQ sidecar 输出到 `outputs/llama2_7b_gptvq_original_w2d2/`，运行日志写入该目录的 `run.log`。重跑前如需保留旧结果，请修改脚本中的 `OUTPUT_DIR`。

也可以直接用命令行运行。下面示例采用相同量化设置并执行层末 codebook M-step：

```bash
cd /path/to/gptvq_hessian
CUDA_VISIBLE_DEVICES=0 python llama.py /path/to/Llama-2-7b-hf wikitext2 \
  --use-vq --wbits 2 --vq-dim 2 \
  --groupsize 2048 --columns-per-group 256 \
  --kmeans-init-method mahalanobis --kmeans-iters 100 \
  --include-m-step \
  --output-dir ./outputs/llama2_7b_gptvq_original
```

`--output-dir` 不是必需参数；没有它时照常量化并评估，但不保存模型和 sidecar。

## 运行 Hessian-only 修改版

推荐编辑 `run_gptvq_hessian.sh` 顶部的 `MODEL_PATH`、`GPU_ID`、`OUTPUT_DIR` 和量化参数，然后执行：

```bash
cd /path/to/gptvq_hessian
bash ./run_gptvq_hessian.sh
```

默认 `TRAIN_METRIC` 和 `ASSIGN_METRIC` 都为 `rdiag2`，即 EM 训练和动态补偿后的最终索引选择都使用 `1/R_jj^2`。日志写入输出目录的 `run.log`。可在脚本顶部将两项分别改为 `original` 或 `rdiag2` 来做消融；其他参数应与原版保持一致。

如需直接运行命令行，下例给出与启动脚本等价的主要参数：

```bash
cd /path/to/gptvq_hessian
CUDA_VISIBLE_DEVICES=0 python llama_hessian.py /path/to/Llama-2-7b-hf wikitext2 \
  --use-vq --wbits 2 --vq-dim 2 \
  --groupsize 2048 --columns-per-group 256 \
  --kmeans-init-method mahalanobis --kmeans-iters 100 \
  --include-m-step \
  --vq-train-metric rdiag2 --vq-assign-metric rdiag2 \
  --output-dir ./outputs/llama2_7b_gptvq_hessian
```

Hessian-only 初步版本要求 `--vq-scaling-blocksize -1`（默认值），并要求加权 EM 使用 `mahalanobis` 或 `kpp` 初始化。分离两处改动的消融实验可将 `--vq-train-metric`、`--vq-assign-metric` 分别设为 `original` 或 `rdiag2`。完整定义见 `README_HESSIAN.md`。

## 如何检查与评测

### 1. 检查 VQ sidecar 是否能重建保存的权重

量化命令完成后运行：

```bash
cd /path/to/gptvq_hessian
python check_vq_export.py ./outputs/llama2_7b_gptvq_hessian
```

成功时会输出 `PASS`。默认最大绝对误差容限为 `1e-3`，可通过 `--atol` 调整。脚本会加载输出目录中的稠密 HF 模型和 `vq_model.pt`，逐层用索引查表重建权重并对比。该检查需要足够的 CPU 内存来加载模型。

### 2. 评估 PPL

量化入口本身会在结束前评估 WikiText-2 PPL。原版与 Hessian 版必须使用同一模型、校准样本数/随机种子、序列长度、VQ 配置和评测数据，才能解释差异。

### 3. 评估下游任务

稠密 HF checkpoint 可直接交给 `lm-evaluation-harness`：

```bash
lm_eval --model hf \
  --model_args pretrained=./outputs/llama2_7b_gptvq_hessian,dtype=auto \
  --tasks piqa,boolq,winogrande,hellaswag,arc_easy,arc_challenge \
  --device cuda:0 --batch_size auto
```

下游评测加载的是 VQ 查表后重建的稠密权重；它验证量化模型效果，不代表以压缩 VQ 格式运行推理。

## 代码改动记录

### Hessian-only 算法

Hessian-only 代码及公式参数保留在 `README_HESSIAN.md`。主要实现位置：

- `gptq_hessian.py`：从 GPTQ 的上三角逆 Hessian 因子对角构造 `1/R_jj^2`，分别传给 EM 训练阶段和在线最终索引阶段。
- `vq_quant_hessian.py`：按坐标或按向量应用距离权重；加权 M-step 使用相应加权均值。
- `llama_hessian.py`：暴露 `--vq-train-metric`、`--vq-assign-metric` 和 `--vq-metric-eps` 参数。

### VQ 导出

- `gptq.py`、`gptq_hessian.py`：量化完成后保留本层可选 scaling 信息和 SVD 配置标记，供导出器读取；默认量化流程不因导出而改变。
- `llama.py`、`llama_hessian.py`：在量化器释放前收集各层码本和 assignments；`--output-dir` 同时保存稠密模型与 VQ sidecar。
- `vq_export.py`：序列化 codebook/indices/scales，并实现 `reconstruct_layer_weight()`。
- `check_vq_export.py`：与 HF 稠密模型逐层比较重建权重。
- 原版和 Hessian 版仍使用不同入口、GPTQ 文件和 VQ 文件；共享的只是导出器及上游公共模块。

## 边界与注意事项

- sidecar 保存的是 VQ 查表结构，不是经过 bit-packing 的完整推理模型；文件体积不能直接当作最终部署模型大小。
- `check_vq_export.py` 使用 `torch.load` 读取研究 artifact。只加载可信来源生成的 `vq_model.pt`。
- `--svd-rank` 会跳过 VQ sidecar，但不会阻止保存 HF 稠密 checkpoint。
- 本次只整理代码和文档，没有安装环境、运行量化、跑 PPL 或执行下游评测；实际实验结果仍需在目标服务器验证。
