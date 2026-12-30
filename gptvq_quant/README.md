# GPTVQ × Qwen3.8-27B 量化工程

本目录基于 [Qualcomm AI Research 的 GPTVQ 官方实现](https://github.com/Qualcomm-AI-research/gptvq)
(论文: *GPTVQ: The Blessing of Dimensionality in LLM Quantization*, arXiv:2402.15319),
适配阿里 **Qwen3.8-27B** (`Qwen3_5ForConditionalGeneration`, 原生多模态稠密模型,
64 层 = 16 × [3×Gated DeltaNet 线性注意力 + 1×Gated Attention 全注意力]) 的量化。

## 目录结构

```
gptvq-quant/
├── gptvq/                     # GPTVQ 官方代码 (git clone)
│   └── qwen.py                # ★ 新增: Qwen3.8-27B 适配入口 (仿 llama.py)
│   └── datautils.py           # 改动: wikitext2 数据集加载兼容 datasets>=3
├── venv/                      # Python 3.13 虚拟环境 (torch 2.15 + transformers 5.x)
│   └── lib/python3.13/site-packages/sitecustomize.py
│                              # 改动: 强制 IPv4 (本机 IPv6 黑洞导致 pip 假死)
├── wheels/                    # 离线 wheel 缓存
├── models/Qwen3.8-27B/        # 原版权重 (bf16, 18 分片, 从 hf-mirror 下载)
├── run_qwen38.sh              # 一键量化脚本 (4-bit VQ 配方)
└── download_model.sh / dl_chunked.sh
```

## 模型适配要点

`gptvq/qwen.py` 相对 `llama.py` 的修改:

1. **模型加载**: `AutoModelForCausalLM` 直接加载多模态组合 checkpoint;
   文本塔通过 `model.model.language_model` 访问 (`embed_tokens/layers/norm`),
   `lm_head` 在顶层。`get_text_model()` 兼容文本/组合两种结构。
2. **量化范围**: 对语言模型每层内所有 `nn.Linear` 做 GPTVQ:
   - 全注意力层: `q/k/v/o_proj`
   - 线性注意力层: `linear_attn.in_proj_qkv/z/b/a`, `linear_attn.out_proj`
   - MLP: `gate/up/down_proj`
   - **保持 FP**: `conv1d`、`A_log`、`dt_bias`、各 norm、`embed_tokens`、`lm_head`、
     视觉塔 (`model.visual.*`)、MTP (`mtp.*`)。`find_layers` 只找 `nn.Linear`,
     `nn.Conv1d` 自动跳过。
3. **true-sequential 分组**: 按层类型区分类注意力投影组和线性注意力投影组。
4. **kwargs 透传**: 用 Catcher 捕获第 0 层 forward 的全部 kwargs
   (attention_mask/position_ids/position_embeddings 等), 原样回放给每层
   (混合架构每层签名一致, 均有 `**kwargs`)。
5. **兼容性**: `transformers>=5` 删除了 `transformers.Conv1D`, qwen.py 注入 dummy
   类型兜底 (gptq.py 中仅 isinstance 检查); 保存用 `save_pretrained`
   替代已废弃的 `Trainer(no_cuda=True)`; wikitext2 数据集加载 fallback 到
   `Salesforce/wikitext` (datasets>=3 移除了脚本数据集)。

### 32GB 显存适配 (vq_quant.py 补丁, 数学上等价)

- `kmeans_m_step_3` 支持 `chunk_size` 沿 N 维分块累计 one-hot 乘积
  (原版一次性物化 `G×N×K` 张量, 4-bit/vq_dim=2 时约 45GB, 80GB 以下显卡必 OOM);
  通过 `--assignment-chunk-size` 同时控制 E-step/M-step。
- `get_groupsize` 对行数不能被 `rows_per_group` 整除的小投影
  (如 `linear_attn.in_proj_a/in_proj_b`, 输出仅 96/48 行) 回退为单行组。
- `find_params` 中 Hessian 加权向量的 tile 次数改为按实际向量数计算,
  兼容上述单行组回退。
- `get_assignments` 改为 matmul 分解 (`qx - 2x·c + hc2`), E-step 提速 ~500×;
  支持 `[D]`/`[1,D]` 坐标权重与 `[1,N,D]` 逐向量权重三种形状。

### Hessian 距离权重实验 (合并自 gptvq_hessian/)

来源: `gptvq_hessian/` (README_HESSIAN.md)。将码本训练 (EM) 与最终在线索引
两个阶段的重要性权重解耦, 并新增 `rdiag2` 模式 (`alpha_j = 1/max(R_jj², eps)`,
`RᵀR = H_damped^{-1}`):

| 参数 | 取值 | 默认 | 含义 |
|---|---|---|---|
| `--vq-train-metric` | original / none / rdiag2 | original | EM (E+M 步) 距离权重 |
| `--vq-assign-metric` | original / none / rdiag2 | original | 动态补偿后最终索引的距离权重 |
| `--vq-metric-eps` | 正浮点 | 1e-12 | R_jj² 数值下限 |

- `original` = 合并前行为 (遵循 `--hessian-weighted-lookups`), 已回归验证逐位不变
- 约束: `rdiag2` 要求 `--vq-scaling-blocksize -1` (避免不匹配归一化坐标);
  带权重时初始化仅支持 `mahalanobis`/`kpp` (cdf 会重排样本导致权重错位, 显式报错)
- 四种对照实验 ( Llama 示例见 gptvq_hessian/README_HESSIAN.md ):
  train/assign 分别取 original/rdiag2 组合即可
- 实现位置: `gptq.py` (`hessian_only_weights` + `fasterquant` 两处选取点),
  `vq_quant.py` (`get_assignments` 三种权重形状 + `find_params` cdf 检查),
  `qwen.py` (参数注册/校验/透传; rdiag2 导出时无 scales, `scale_blocksize=-1`)

## 快速开始

```bash
# 1. 环境 (已装好可跳过; 离线安装)
./venv/bin/pip install --no-index --find-links=wheels torch transformers \
    datasets accelerate sentencepiece tqdm numpy

# 2. 跑量化 (默认物理 GPU4, 4-bit VQ 论文最优配方, 输出到 ./quantized/)
bash run_qwen38.sh
```

常用调参 (追加在 run_qwen38.sh 之后透传给 qwen.py):

| 目的 | 参数 |
|---|---|
| 3-bit VQ | `--wbits 3 --groupsize 32768` |
| 2-bit VQ | `--wbits 2 --groupsize 8192` |
| 普通 GPTQ (非 VQ) | 去掉 `--use-vq`, 加 `--wbits 4 --groupsize 128` |
| RTN baseline | `--nearest --wbits 4` |
| 只测 FP16 困惑度 | `--no-quant --wbits 16` |
| 换 GPU | `FREE_GPU=0 bash run_qwen38.sh` |

内存需求: 模型 bf16 约 55GB 常驻 CPU 内存 (本机 500G 内存, 单卡 32G 显存即可跑,
逐层搬上 GPU)。校准默认 wikitext2 128 条 × 2048 token。

## 输出说明

- 终端打印逐层量化日志与 wikitext2 困惑度 (FP16 与量化后对比)。
- `--output-dir` 保存的是 **fake-quant 后的完整 bf16 权重** (官方仓库行为,
  VQ 码本打包/压缩格式需按论文自行实现), 可用 transformers/vLLM 直接加载
  做精度评测 (lm-evaluation-harness 等)。
- 本次完整运行结果 (2026-11-17, 4×RTX5090, ~5.3h):
  **wikitext2 ppl = 7.13** (4-bit VQ, 128 校准样本, 100 kmeans iters + M-step)。
- `quantized/qwen3.8-27b-gptvq` 是文本塔量化模型;
  `merge_full_model.py` 将其合并回原多模态 checkpoint 得到
  `quantized/qwen3.8-27b-gptvq-full` (量化 LM + 原始视觉塔/MTP, 已通过
  张量级验证)。
- 2026-11-18 全量 **2-bit** 运行 (含 GDN, ~1.6h): **wikitext2 ppl = 8.32**。
  导出分片 `quantized/export_shards_w2/` 经 `assemble_export.py` 打包为
  `quantized/qwen3.8-27b-gptvq-w2-vqexport/` (15.2GB, 与
  `/data/models/quantized_models/gptvq/Llama-2-7b-hf_w2_vq_2_export` 同格式):
  `vq_config.json` (全局参数 + 496 个量化模块元数据) + `model.safetensors`
  (vq_codebook fp32 / vq_indices 4-bit 双打包 / vq_scales fp32 + 全精度张量)。
  导出→重建与 fake-quant 模型**逐位一致**; GDN 的 conv1d/A_log/dt_bias、
  视觉塔、MTP 与原模型逐字节相同。

## 网络备注

- huggingface.co 不可达, 走 `HF_ENDPOINT=https://hf-mirror.com`(模型/数据集)。
- 本机 IPv6 路由黑洞, venv 内已通过 `sitecustomize.py` 强制 IPv4。
- pypi 走清华镜像 (`-i https://pypi.tuna.tsinghua.edu.cn/simple`)。
