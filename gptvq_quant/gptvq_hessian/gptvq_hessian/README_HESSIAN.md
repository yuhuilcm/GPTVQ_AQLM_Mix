# GPTVQ Hessian-only 修改版

官方仓库：https://github.com/Qualcomm-AI-research/gptvq

下载版本：`fd8a3ced81f767018a28a51a91af96777f885f9f`。

官方原文件保留。修改版采用独立文件名：

| 原版文件 | 修改版文件 | 主要修改 |
|---|---|---|
| `llama.py` | `llama_hessian.py` | 新命令行参数，调用修改版模块 |
| `gptq.py` | `gptq_hessian.py` | 构造并分别传递 EM、在线索引的重要性 |
| `vq_quant.py` | `vq_quant_hessian.py` | 兼容两类距离权重的分块查找，补充分组元数据 |

导入关系为 `llama_hessian.py → gptq_hessian.py / vq_quant_hessian.py`。数据加载、标量量化等公共模块继续复用官方原文件。

此版本只实现初步的 EM/在线索引实验。保留原版补偿公式、初始化方式、码本低比特量化与层末码本优化。按用户要求未安装运行依赖、未运行测试或 LLM 实验。

## 重要性定义

阻尼 Hessian 为 H_d，分解后上三角矩阵 R 满足：

\[
R^T R=H_d^{-1}.
\]

代码在这个时刻仍使用变量名 `Hinv` 保存 R。新模式 `rdiag2` 使用：

\[
\alpha_j=\frac{1}{\max(R_{jj}^2,\epsilon)}.
\]

重要性每个线性层计算一次，并按实际输入列切片。采用 FP32 运算，默认 epsilon=1e-12；它作用于平方后的分母。异常、非正的 Cholesky 对角线会给出明确错误。

在 EM 中，alpha 同时传给 `get_assignments()` 和 `kmeans_m_step_3()`，因此 E-step 使用加权平方距离，M-step 使用对应的加权均值。此版本保持 p=2。

## 新增参数

| 参数 | 可选值 | 默认值 | 含义 |
|---|---|---|---|
| `--vq-train-metric` | `original` / `none` / `rdiag2` | `original` | 码本训练中 E、M 两步的权重 |
| `--vq-assign-metric` | `original` / `none` / `rdiag2` | `original` | 动态补偿后确定最终索引的距离权重 |
| `--vq-metric-eps` | 正的有限浮点数 | `1e-12` | R_jj² 的数值下限 |

- `original`：遵循官方 `--hessian-weighted-lookups` 开关。在 d>1 且该开关开启时，EM 使用 R_jj，在线索引使用 1/R_jj；否则该阶段不加权。
- `none`：明确关闭该阶段的距离加权，即使官方开关已开启。
- `rdiag2`：明确在该阶段使用上述 1/R_jj²，不依赖官方加权开关；显式选择时也支持 d=1。

为避免误把 rdiag2 用在不匹配的归一化坐标上，初版要求 `--vq-scaling-blocksize -1`。EM 加权使用 `mahalanobis` 或 `kpp` 初始化；不接受 `cdf`，因为原版 cdf 会排序权重样本却没有同步排列每个样本的重要性。

## 运行方式

在已有 GPTVQ 依赖及 GPU 环境中，进入本目录运行。下面以 Llama2-7B、二维、索引平均 2 bit/weight 为例。模型路径需替换为你的 checkpoint。

```bash
python llama_hessian.py /path/to/Llama-2-7b-hf wikitext2 \
  --use-vq --wbits 2 --vq-dim 2 \
  --groupsize 2048 --columns-per-group 256 \
  --kmeans-init-method mahalanobis --kmeans-iters 100 \
  --vq-scaling-blocksize -1 \
  --codebook-bitwidth 8 --quantize-per-codebook \
  --hessian-weighted-lookups --include-m-step \
  --vq-train-metric rdiag2 \
  --vq-assign-metric rdiag2
```

四种对照仅替换最后两项，其他参数完全相同：

| 实验 | `--vq-train-metric` | `--vq-assign-metric` |
|---|---|---|
| 原版加权规则 | `original` | `original` |
| 只改 EM | `rdiag2` | `original` |
| 只改在线索引 | `original` | `rdiag2` |
| 两处同时修改 | `rdiag2` | `rdiag2` |

上表的命令保留 `--hessian-weighted-lookups`，以确保 `original` 一侧对应官方加权行为。如果要比较完全不加权的距离，两个新参数都设为 `none`；GPTQ 的 Hessian 补偿仍照常执行。

第一次分离观察 EM/索引的影响时，可以让所有对照共同去掉 `--include-m-step`；比较完整配置时再统一添加。它不控制聚类中的 M-step，而是控制层末固定索引的码本优化。

如果使用 d=4、索引平均位宽仍为 2，则替换为：

```text
--vq-dim 4 --groupsize 65536 --columns-per-group 256
```

此时每码本有 256 个四维码字。上述两种配置的索引与码字理想开销均为 2.125 bit/weight，不含额外尺度等元数据。

原版仍可通过 `python llama.py ...` 独立运行。

## 保存模型与测试下游任务

修改版直接调用 `model.save_pretrained()` 和 `tokenizer.save_pretrained()` 保存，
不再创建 Trainer 或 TrainingArguments。运行量化时增加：

```bash
--output-dir /path/to/gptvq_hessian_model
```

权重采用 safetensors 保存，单个分片上限为 5GB，保持模型当前 dtype。
保存的是已经通过码本与索引展开的稠密浮点权重，可以使用标准 Hugging Face 接口加载。
文件大小和推理显存仍按稠密浮点模型计算，不是位打包的 VQ 压缩格式。

对于 VQ 运行，输出目录还会增加 `vq_model.pt` 和 `vq_manifest.json`，保存每个量化线性层的码本、索引及可选 scaling。此 sidecar 是便于实验留档和权重重建的研究格式，不提供压缩推理 kernel。可用 `python check_vq_export.py <output-dir>` 对照稠密权重验证查表重建。设置 `--svd-rank` 时跳过 sidecar，仍保存 HF 稠密模型。原版入口也支持相同的 VQ sidecar 保存。

中英文完整说明见 [`README_CN.md`](README_CN.md) 和 [`README_EN.md`](README_EN.md)。

例如用已有评测环境测试下游任务：

```bash
lm_eval --model hf \
  --model_args pretrained=/path/to/gptvq_hessian_model,dtype=auto \
  --tasks piqa,boolq,winogrande,hellaswag,arc_easy,arc_challenge \
  --device cuda:0 \
  --batch_size auto
```

## 具体修改位置

### gptq_hessian.py

1. `hessian_only_weights()`：构造 1/R_jj²。
2. `GPTQ.fasterquant()` 的参数列表：新增两个独立阶段开关及 epsilon。
3. Cholesky 完成后：创建该层的重要性缓存。
4. `find_params()` 调用前：根据训练开关选取 EM 的重要性。
5. `vq_quantize()` 调用前：根据在线开关选取当前 d 列的重要性。

### vq_quant_hessian.py

1. `get_assignments()`：明确区分 `[D]`、`[1,D]` 的坐标权重和 `[1,N,D]` 的逐向量权重。分块时只有后者随 N 切分，坐标权重重复用于每个分块，避免丢失后续块。
2. `get_groupsize()`：在没有显式指定每组列数的分支也记录 `rows_per_group`，供训练重要性的重复排列使用。
3. `find_params()`：对 cdf 与逐样本加权的不兼容情况给出错误提示。
4. `kmeans_m_step_3()` 的加权均值公式沿用原实现，不重复修改或再次对 alpha 求倒数。

### llama_hessian.py

1. 导入修改版 GPTQ 和 VQ 模块。
2. 注册新增参数，并在加载大模型前检查不兼容选项。
3. 将三个参数传给每个线性层的 `fasterquant()`。

## 当前边界

- 1/R_jj² 在多维 VQ 中作为对角代理使用，没有改成完整块 Hessian 距离或配套块最优补偿。
- 不包含之前讨论的加权码本 INT8 参数搜索；那是后续独立实验。
- 继承原版对模型与依赖版本的要求，以及稠密重建权重用于精度评估的输出方式。
- 本次未执行测试，不能将代码修改完成理解为已确认 PPL 提升。
