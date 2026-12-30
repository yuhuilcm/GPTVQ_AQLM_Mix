# PPL 评测方法说明(wikitext2,与本文档所在工程结果对齐)

本文档精确描述本工程对 Qwen3.8-27B 各量化模型测 wikitext2 ppl 的方法。
其他工程结果与本工程不一致时,请逐条核对第 4 节的差异点。

## 1. 一句话命令

```bash
cd /data/heyingcai/gptvq-quant/gptvq
CUDA_VISIBLE_DEVICES=0,1,2,4 ../venv/bin/python qwen.py <模型目录> wikitext2 --no-quant --wbits 16 --parallel 4
# 输出:逐窗口序号(0..144),最后一行打印 ppl 浮点数
```

- `<模型目录>`:bf16 稠密模型目录(含 config.json + model.safetensors)。
  对 `*-vqexport` 压缩格式目录,先解码成稠密再测(见第 5 节)。
- `--no-quant --wbits 16`:加载后不做任何量化,纯评测。
- `--parallel 4`:4 卡张量并行加速;单卡路径(`--parallel 1`)数值完全一致,只是慢。
- 评测代码:`gptvq/qwen.py` 的 `qwen_eval_multi()` / `qwen_eval()`;数据加载:`gptvq/datautils.py` 的 `get_wikitext2()`。

## 2. 数据与分词(常见不一致的重灾区)

```python
# datautils.get_wikitext2
traindata = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")  # 训练集仅校准时用
testdata  = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
tokenizer = AutoTokenizer.from_pretrained(模型目录, use_fast=False)
testenc   = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")   # 所有行用 "\n\n" 拼接后一次分词
```

- 数据集:**wikitext-2-raw-v1 的 test split**(原始文本版,不是 wikitext-103,不是已 tokenize 版)。
- 拼接方式:全部文本行用 `"\n\n"` join 成一整段再分词(不保留原始行边界 token)。
- tokenizer:被测模型自己的 tokenizer(`use_fast=False` 慢速版)。
- 本环境下载走 `HF_ENDPOINT=https://hf-mirror.com`。

## 3. 切窗与 ppl 计算(与 harness 逐行对应)

```python
# qwen.py qwen_eval_multi,testenc = testenc.input_ids,形状 [1, N]
nsamples = N // 2048                     # 向下取整,Qwen tokenizer 下 = 145;尾部不足 2048 的 token 直接丢弃
model.seqlen = 2048                      # 硬编码

# 逐窗口(共 145 个):
for i in range(nsamples):
    batch = testenc[:, i*2048 : (i+1)*2048]        # 非重叠、连续切窗
    # 每个窗口独立前向(model(batch)),无 attention_mask,
    # 即因果注意力只在本窗口 2048 token 内 —— 窗口之间无任何上下文传递
    # ... 逐层跑完后:
    lm_logits  = lm_head(norm(hidden))              # [1, 2048, V]
    shift_logits = lm_logits[:, :-1, :]             # 前 2047 个位置的预测
    shift_labels = labels[:, 1:]                    # 后 2047 个 token
    loss = CrossEntropyLoss(shift_logits, shift_labels)   # 对 2047 个位置取均值
    nlls.append(loss.float() * 2048)

ppl = exp( sum(nlls) / (145 * 2048) )
```

要点:

| 项 | 本工程的做法 |
|---|---|
| 窗口 | **非重叠**,连续切,145 个 2048-token 窗口 |
| 上下文 | 每个窗口只有自身 2048 token,首 token 不被预测(无跨窗口上下文) |
| 预测方式 | teacher forcing(一次前向算所有位置),**非自回归生成** |
| 每窗口计分 token 数 | 2047(shift 后) |
| 分母 | 145 × 2048(注意分子乘的也是 2048,两者相消,等价于各窗口 CE 均值的平均) |
| 模型精度 | `torch_dtype="auto"` → 我们的模型是 bf16;logits 在 bf16 下算,CE 后 `.float()` |
| use_cache | 评测时关闭 |

## 4. 与其他工程对不齐时,按此清单排查

按影响从大到小排列:

1. **滑窗是否重叠**:stride < seqlen(如 stride 512/1024)时每个 token 有更长上下文,
   ppl 会明显偏低。本工程 stride = seqlen = 2048(不重叠)。
2. **数据集版本**:wikitext-2-raw-v1 vs wikitext-103 vs wikitext-2-v1(非 raw);
   raw 版含原始换行/大小写,token 数与分布都不同。
3. **文本拼接方式**:行与行之间是否 join `"\n\n"`、是否加 BOS/EOS、是否逐行独立分词。
4. **tokenizer**:必须用被测模型自己的 tokenizer;不同 tokenizer 切分差异直接导致 ppl 不可比。
5. **序列长度**:2048 vs 1024 vs 4096,窗口越长上下文越多,ppl 越低。
6. **窗口数 / 截断**:是否取全量(145 窗)、是否截前 N token;尾部处理(丢弃 vs 补齐)。
7. **计分范围**:首 token 是否计入分母;跨窗口时是否用上一窗口最后 token 预测下一窗口首 token
   ( sliding window 实现常这么做,本工程不做)。
8. **权重/计算精度**:bf16 vs fp16 vs fp32 权重,logits dtype,CE 前是否 upcast。
9. **是否真在评测同一个权重**:确认 `--no-quant` 路径(本工程)还是又过了一遍量化。

## 5. 测 vqexport 压缩格式模型(format_version 2)的 ppl

`qwen.py` 不能直接读 vqexport,需先解码成稠密 bf16:

```bash
cd /data/heyingcai/gptvq-quant
./venv/bin/python vqexport_decode.py quantized/<模型>-vqexport --write /tmp/<模型>-dense \
  && cd gptvq \
  && CUDA_VISIBLE_DEVICES=0,1,2,4 ../venv/bin/python qwen.py /tmp/<模型>-dense wikitext2 --no-quant --wbits 16 --parallel 4
```

## 6. 本工程已测参考值(wikitext2 test,145 窗 × 2048)

| 模型 | ppl |
|---|---|
| fp16/bf16 原始 Qwen3.8-27B | 7.054 |
| GPTVQ w4(压缩后实测) | 7.0941 |
| GPTVQ w3(压缩后实测) | 7.2643 |
| GPTVQ w3-agent(压缩前稠密实测) | 7.385 |
| GPTVQ w2(baseline) | 8.319 |
| GPTVQ w2 rdiag2 | 8.426 |

复现注意:多卡并行评测无随机性;窗口顺序固定,同一目录重复跑结果应完全一致
(±0.001 以内属浮点归约次序噪声)。
