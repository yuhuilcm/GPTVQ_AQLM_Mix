# Agent 校准数据集构建说明(ToolACE)

供 AWQ 等量化工程参考复用。本文档完整描述 GPTVQ 工程(Qwen3.8-27B)中
agent 域校准数据的来源、筛选、渲染、tokenize、切窗全过程及量化时的使用参数。
所有随机步骤 seed=0,可逐位复现。

参考实现:`build_agent_cal.py`(GPTVQ 工程根目录),数据产物:`agent_cal/`。

## 1. 数据来源

- **原始数据集**:HuggingFace `Team-ACE/ToolACE`(开源 agent 工具调用数据集)
- 本地副本:`agent_cal/data.json`,共 **11,300 条**,单条结构:
  ```json
  {
    "system": "<文本头>[{\"name\": ..., \"parameters\": ...}, ...]  <内嵌的工具 JSON schema>",
    "conversations": [
      {"from": "user",      "value": "..."},
      {"from": "assistant", "value": "[工具名(key=\"value\", ...)] 可能含多调用"},
      {"from": "tool",      "value": "<工具返回的 JSON 字符串>"},
      ...
    ]
  }
  ```
  特征:system prompt 内嵌工具 JSON schema;assistant 以 `[Name(args)]` 文本形式发起调用;
  tool 消息为真实(合成流程生成的)JSON 返回;多步轨迹 = assistant/tool 消息交替多轮。

## 2. 样本筛选(11,300 → 2,400 条)

| 类别 | 条数 | 筛选/构造方式 |
|---|---|---|
| 真实多步轨迹 | **800** | assistant 消息数 ≥ 2 的样本,全部使用(不抽样) |
| 合成多步链 | **400** | 从单步样本构造:随机取 1 个 base 单步样本,取其 1~3 个工具名,为每个工具名随机找 1 个**共享同名工具的其他单步样本**串成链(尝试上限 6000 次,去重) |
| 单步样本 | **1,200** | 从剩余单步样本中 random.sample 抽取 |
| 合计 | 2,400 | |

合成链的目的:ToolACE 真实多步只有 800 条,扩充"共享工具的多步连续执行"模式
(前一个调用结果影响后续调用的参数),强化多步执行 + 结果观测的分布覆盖。

## 3. 文本渲染(纯文本轨迹,逐字段模板)

`render(sample, chain)` 将样本渲染为如下纯文本(段落间用 `\n\n` 连接):

1. **System 头**:ToolACE 的 system 把工具 JSON 嵌在文本中;用括号配平法从首个
   `[{"name"` 起提取工具 JSON 数组,JSON 之前的文本作为 header 保留。
2. **工具表**:只保留轨迹中**实际用到**的工具(base 与 chain 并集),且**最多 4 个**,
   输出为 `Available tools:\n` + 工具 JSON 数组(ensure_ascii=False)。
3. **User**:首个 user 消息原文,前缀 `User: `。
4. **逐步执行**(对每个 assistant 消息,用正则 `\[([^\[\]]+?)\((.*?)\)\]` 解析每个调用):
   ```
   Thought: I will call {name} with the required parameters.

   Action: {name}({args})

   Observation: {tool 消息 value 原文(JSON 字符串)}
   ```
   Observation 按顺序消费 tool 消息(第 k 个调用配第 k 个 tool 返回)。
5. **收尾**(真实多步/单步):
   ```
   Thought: I have all the information needed. Final answer: task completed.
   ```
   合成链:每个子任务前插 `User: Continue with sub-task {k}: {子任务 user 原文}`,
   最后 `Thought: All sub-tasks are complete. Final answer: completed {N} sub-tasks successfully.`

最终 2,400 段文本先 `random.shuffle`(seed=0),再用 `\n\n` join 成一整段。

## 4. Tokenize 与切窗

- **分词器**:被量化模型自己的 tokenizer(`AutoTokenizer,use_fast=False`,Qwen 词表;
  **不加 BOS/EOS**,Qwen tokenizer 默认也不加)。
- 拼接后总序列:**1,291,471 token**。
- **切窗**:`SEQLEN = 2048`,随机起点(`random.randint(0, len-SEQLEN-1)`)连续切
  **300 段**(窗口允许重叠),`torch.stack` 保存。
- 产物:`agent_cal/cal_segments.pt` [300, 2048] int64,`meta.json` 记录统计。

## 5. 量化时的使用参数(GPTVQ 侧)

- 从 300 段中 `random.sample` 取 **256 段**(`--nsamples 256`,seed=0);
  300 > 256 是故意留的富余。
- 每段 2048 token 独立前向,只取各层激活统计(Hessian);
  **target/loss 不参与校准**,因此 loader 中 target 未做 shift/-100 掩码,不影响量化。
- 实际校准输入量:**256 × 2048 = 524,288 token**。
- 质量报告仍用 wikitext2 test(145×2048 非重叠窗)出 ppl,保证与 wikitext2 校准的模型可比。

## 6. 复现步骤

```bash
# 1) 下载 ToolACE(HF)得到 data.json(11,300 条),放入 agent_cal/
# 2) 构建校准语料(seed=0)
python build_agent_cal.py        # -> agent_cal/cal_segments.pt [300, 2048] + meta.json
# 3) 量化时(GPTVQ 示例)
python qwen.py <model> agentcal --nsamples 256 --wbits 2 ...   # 取 256 段校准
```

## 7. 给 AWQ 复用的建议

- 校准样本就是 `cal_segments.pt` 里的 2048-token 段(token ids),
  直接按 `[nsamples, seqlen]` 喂给 AWQ 的校准数据接口即可(取前 256 段或重采样均可)。
- 若需要重新生成:照第 3 节的渲染模板和第 4 节的切窗参数,
  用**你自己模型的 tokenizer** 重新分词(词表不同 token 数会变,段数 300/nsamples 256 可不变)。
- 建议保留的三个分布要点:① system 中的工具 schema JSON;② Thought/Action/Observation
  交替的多步结构(含真实 JSON 观测);③ 约 1/3 的单步样本保底通用工具调用模式。
- 注意:该语料为 **agent 域专精**语料。用它校准的模型在通用文本(如 wikitext2)上
  ppl 会变差(2bit 下显著),评估时建议在 agent 域 held-out 数据上对比,勿只看通用域 ppl。
