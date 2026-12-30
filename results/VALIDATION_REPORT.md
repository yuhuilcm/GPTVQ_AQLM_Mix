# GPTVQ × AQLM 小规模算法效果验证报告（不做全模型生产量化）

- 工作目录：`/data/yuhui/soft/GPTVQ_AQLM_Mix`（隔离环境 `.venv`，基于 `yuhui_aqlm` 加 `--system-site-packages`）。
- GPU 使用：仅物理 4、7 号卡；全程未使用 5、6 号卡。模型常驻 CPU 内存，单层流式上 GPU 计算。
- 量化格式基准：GPTVQ `vq_dim=2, wbits=3`（6-bit 索引按 4in3 打包即 3.0 bit/w；每 16 行 × 256 列块一本 64 质心码本，码本 INT8 存储；64 列一组 scale 存 FP16）。Linear 权重部分磁盘位宽含码本与 scale 实测约 **3.508 bit/w**（运行时码本转 BF16，和现有 GPTVQ vLLM 插件完全一致）。
- 所有增强变体均做**导出舍入**（INT8 per-codebook 码本 + FP16 scale）后再在独立选择集 H 上挑最优 checkpoint；报告指标从不参与模型选择。
- 数据切分：固定种子 2026；wiki 训练 128 条（mix 用其中前 64 条），agent 训练 128 条（mix 用前 64 条），选择集 16 wiki + 16 agent，报告集另取 32 wiki + 32 agent，互不重叠。

## 1. 模块级消融（81 组全部完成）

测试模块：`L0 linear_attn.in_proj_qkv`、`L0 mlp.down_proj`、`L3 self_attn.o_proj`。报告指标为固定报告 H 上的相对平方输出误差 `tr(E H E^T)/tr(W H W^T)`。

| 变体 | Linear 磁盘 bit/w | 是否改格式/内核 | mix 校准 wiki 报告变化均值（范围） | mix 校准 agent 报告变化均值（范围） |
|---|---:|---|---:|---:|
| 官方基线 base_s4 | 3.508 | 否 | +0.00%（+0.00~+0.00%） | +0.00%（+0.00~+0.00%） |
| base_s16（连续 scale，不量化 log scale） | 3.508 | 否 | -2.05%（-2.13~-1.95%） | -2.12%（-2.36~-1.78%） |
| s4_refine（4-bit scale 起步 + C/s 精修 32 步） | 3.508 | 否 | -4.39%（-6.15~-3.09%） | -4.29%（-4.60~-4.04%） |
| s16_refine（连续 scale + C/s 精修 32 步） | 3.508 | 否 | -5.89%（-7.19~-4.85%） | -5.68%（-6.44~-4.61%） |
| sb32_s16（scale 间距 32 列） | 3.758 | scale bit/w +0.25，需改内核路由 | -9.77%（-10.00~-9.44%） | -9.90%（-10.32~-9.68%） |
| sb32_s16_refine（32 列 scale + 精修） | 3.758 | scale bit/w +0.25，需改内核路由 | -15.05%（-15.95~-14.01%） | -15.43%（-16.28~-14.92%） |

补充观察：
- scale 精修（`s_only`）贡献精修收益的约 6~7 成，码本精修（`c_only`）再叠加；联合精修最好且步数仍可增加（部分后段步有振荡，配合 cosine lr decay 和早停会更稳）。
- 事后贪心重索引（`reassign`）在全部 9 组模块×校准组合中候选选择集误差均高于重索引前，采纳次数为 **0**（候选误差常见 +10%~+80%）。原因是忽略了 GPTQ 的跨列误差补偿结构。
- 校准域比值（`base_s4`）：纯 agent 校准相对纯 wiki 校准，wiki 报告误差平均变为 2.47×、agent 报告误差变为 0.254×；1:1 mix 校准的 wiki 误差仅为 1.15×（范围 1.14~1.17），而 agent 误差降到 0.299×。

完整 81 组表：`results/module_ablation_summary.md`；AQLM 模块 H 参考：`results/aqlm_module_h_reference.json`。

## 2. 第 0 层整层对照（6 个 GPTVQ 配方 + 已有 AQLM 参考）

输入：完全相同的第 0 层 BF16 输入激活（32 条 wiki 报告序列 + 32 条 agent 报告序列），teacher 为原始 BF16 第 0 层输出。GPTVQ 为 true-sequential 量化第 0 层所有 8 个 Linear。

| 第 0 层模型 | 校准域 | wiki 局部 NMSE | agent 局部 NMSE | 相对 GPTVQ base_s4(wiki) wiki | 相对 GPTVQ base_s4(wiki) agent |
|---|---|---:|---:|---:|---:|
| l0_base_s4_wiki | wiki | 3.0881e-04 | 4.8316e-04 | +0.0% | +0.0% |
| l0_base_s4_agent | agent | 5.1887e-04 | 1.5025e-04 | +68.0% | -68.9% |
| l0_base_s4_mix | mix | 3.3385e-04 | 1.6991e-04 | +8.1% | -64.8% |
| l0_s16_mix | mix | 3.1822e-04 | 1.5938e-04 | +3.0% | -67.0% |
| l0_s16_refine_wiki | wiki | 2.7787e-04 | 4.6744e-04 | -10.0% | -3.3% |
| l0_s16_refine_mix | mix | 3.1599e-04 | 1.5779e-04 | +2.3% | -67.3% |
| 参考 AQLM aqlm3_scale4_beam1_agentcal | 见 checkpoint | 8.1145e-04 | 1.7051e-04 | — | — |
| 参考 AQLM aqlm3_scale4_beam4_agentcal | 见 checkpoint | 8.3257e-04 | 1.8947e-04 | — | — |
| 参考 AQLM aqlm3_scale4_beam4_wikicalib | 见 checkpoint | 2.7997e-04 | 7.5532e-04 | — | — |
| 参考 AQLM aqlm2_scale4_beam4_agentcal | 见 checkpoint | 2.8950e-03 | 6.0709e-04 | — | — |
| 参考 AQLM aqlm2_scale4_beam4_wikicalib | 见 checkpoint | 9.5490e-04 | 3.2394e-03 | — | — |

- mix 校准 + 连续 scale + 精修（`l0_s16_refine_mix`）相对 `base_s4` mix 基线：wiki 局部 NMSE 降低 5.4%，agent 局部 NMSE 降低 7.1%。

## 3. 前 4 层 true-sequential 连续量化（层 0~3：3 个 GDN + 1 个全注意力）

训练样本 64 条（mix 为 32 wiki + 32 agent），`n_sel` 32 条；评估在完全相同的 32 条 wiki 和 32 条 agent 报告序列上。`local` 表示给定当前候选输入时的单层局部相对误差；`prop` 表示从嵌入开始连续经过前 k 层量化模型后与原始 BF16  teacher 对应层输出的累计相对误差。

### blk4_base_s4_wiki（calib=wiki, recipe=base_s4）

| 层 | 类型 | local wiki | local agent | 累计 prop wiki | 累计 prop agent |
|---:|---|---:|---:|---:|---:|
| 0 | linear_attention | 3.0881e-04 | 4.8316e-04 | 3.0881e-04 | 4.8316e-04 |
| 1 | linear_attention | 2.1246e-04 | 3.1681e-04 | 6.4117e-04 | 1.4602e-03 |
| 2 | linear_attention | 1.0739e-03 | 5.7920e-04 | 2.3317e-03 | 3.2912e-03 |
| 3 | full_attention | 4.0138e-04 | 3.0549e-04 | 2.1229e-03 | 2.8575e-03 |

### blk4_base_s4_mix（calib=mix, recipe=base_s4）

| 层 | 类型 | local wiki | local agent | 累计 prop wiki | 累计 prop agent |
|---:|---|---:|---:|---:|---:|
| 0 | linear_attention | 3.3385e-04 | 1.6991e-04 | 3.3385e-04 | 1.6991e-04 |
| 1 | linear_attention | 2.3938e-04 | 1.0079e-04 | 7.3855e-04 | 3.7266e-04 |
| 2 | linear_attention | 1.2223e-03 | 2.7949e-04 | 2.6496e-03 | 9.1560e-04 |
| 3 | full_attention | 4.4939e-04 | 1.2015e-04 | 2.4990e-03 | 9.2021e-04 |

### blk4_s16_refine_mix（calib=mix, recipe=s16_refine）

| 层 | 类型 | local wiki | local agent | 累计 prop wiki | 累计 prop agent |
|---:|---|---:|---:|---:|---:|
| 0 | linear_attention | 3.1599e-04 | 1.5779e-04 | 3.1599e-04 | 1.5779e-04 |
| 1 | linear_attention | 2.2849e-04 | 9.4287e-05 | 6.4800e-04 | 3.1340e-04 |
| 2 | linear_attention | 1.2035e-03 | 2.7517e-04 | 2.4775e-03 | 7.9686e-04 |
| 3 | full_attention | 4.3038e-04 | 1.1183e-04 | 2.3039e-03 | 7.9534e-04 |

- 4 层块末尾累计 prop wiki：`base_s4(wiki)=2.1229e-03`，`base_s4(mix)=2.4990e-03`，`s16_refine(mix)=2.3039e-03`。
- 4 层块末尾累计 prop agent：`base_s4(wiki)=2.8575e-03`，`base_s4(mix)=9.2021e-04`，`s16_refine(mix)=7.9534e-04`。
- `s16_refine(mix)` 相对 `base_s4(mix)`：累计 wiki 误差 -7.8%，累计 agent 误差 -13.6%。且 4 层 × 2 域共 8 组局部误差全部低于 `base_s4(mix)`。

## 4. 部分模型端到端 NLL 探针（仅前 4 层量化，后 60 层 BF16）

口径：64 层全部流式前向，wikitext-2 官方 test 前 16 个非重叠 2048-token 窗 + 8 条留出的 agent 报告序列做 teacher-forcing NLL；配对方差按窗口/序列级 ΔNLL 计算 95% CI（±1.96·std/√N）。这是小样本探针，**不是全量 145 窗 PPL，也不是 robot_lab 评测**。

- BF16 基线：wiki mean NLL = `1.890293`（子集 PPL `6.6213`），agent mean NLL = `2.294501`。

| 部分量化模型 | wiki ΔNLL 相对 BF16（95% CI） | 折算 wiki PPL 相对变化 | agent ΔNLL 相对 BF16（95% CI） |
|---|---:|---:|---:|
| blk_base_wiki | +0.00297 ± 0.00212 | +0.297% | -0.07308 ± 0.05687 |
| blk_base_mix | +0.00296 ± 0.00410 | +0.296% | -0.02064 ± 0.03433 |
| blk_enh_mix | -0.00075 ± 0.00350 | -0.075% | -0.02347 ± 0.01937 |

解读注意：
- `blk_enh_mix` 的 wiki ΔNLL 均值接近 0 且置信区间跨 0，而两个 `base_s4` 基线的 wiki ΔNLL 均为小的正值；在前 4 层量化尺度上，增强配方没有可测出的 wiki NLL 退化，同时 agent 序列 NLL 略有下降。
- 但历史实验多次证明 Wiki PPL/局部 NLL 改善不保证 robot_lab 长链路 Agent 分数提升；且此处只有 8 条 agent 序列、16 个 wiki 窗。要确认最终部署精度，仍需下一步做完整 64 层量化 + 全量 145 窗 PPL + robot_lab 多轮评测（本次按用户要求未执行全量量化）。

## 5. 对 2/3 bit 选型的结论建议

1. **首选零格式改动方案：GPTVQ-w3 部署格式 + 混合校准（wiki:agent=1:1）+ 连续 scale（`vq_scaling_n_bits=16`）+ 冻结索引 C/s 精修（32~48 步、带 cosine lr 与早停）**。它在完全不改线上 vLLM 内核、不增加磁盘位宽的前提下，在模块（平均约 -5.9% / -5.7%）、第 0 层整层和 4 层块上都稳定降低跨域重构误差。
2. **混合校准是 agent 鲁棒性的关键来源**：相比纯 wiki 校准，它用很小的 wiki 域代价换取了大幅的 agent 域误差下降，这与仓库里 GPTVQ-w3-agent 在 robot_lab 上优于 wiki 校准版的历史趋势一致。
3. **若愿意做小范围内核模板化改动，可试 `scale_blocksize=32`（FP16 scale）**：它在模块上带来约 -10%（不精修）/ -15%（叠加精修）的误差下降，代价是 Linear 磁盘位宽从 3.51 增至约 3.76 bit/w，并需修改 `gptvq_gemv.cu` 的 `kScaleBlocksize` 与 `triton_kernel.py` 的 `scale_blocksize == 64` 路由判断。建议放在零改动方案全量验证之后。
4. **不推荐纯 2-bit 全量作为“精度损失小”的主力方案**：已有全量实验（PPL +16~18%、MMLU-Pro -0.13、robot_lab 大量空消息 infra 致死）和本次模块/层 0 参考均支持这一判断。若预算必须在 2~3 bit 间折中，优先在同一 GPTVQ 插件内做模块级 w2/w3 混合（GDN `linear_attn` 保持 w3），且不要做事后贪心重索引。

## 6. 文件索引

- 算法实现：`mix_quant/packed.py`、`mix_quant/refine.py`、`mix_quant/engine.py`、`mix_quant/layer_ops.py`、`mix_quant/stream_eval.py`、`mix_quant/calib.py`。
- 模块消融原始 JSON：`results/module_ablation/*.json`（81 个）；汇总表：`results/module_ablation_summary.md`。
- 第 0 层汇总：`results/layer0_validation/layers0_0/*/summary.json`；AQLM 参考：`results/aqlm_layer0_reference.json`、`results/aqlm_module_h_reference.json`。
- 4 层块汇总：`results/layer_blocks/layers0_3/*/summary.json`；部分模型 NLL：`results/partial_ppl_blk4/`。
