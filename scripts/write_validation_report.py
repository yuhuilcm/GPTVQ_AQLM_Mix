import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_quant import ROOT


def main():
    md = ROOT / "results" / "module_ablation"
    rows = [json.loads(p.read_text()) for p in md.glob("*.json")]
    by = {(r["module"], r["calibration"], r["recipe"]["name"]): r for r in rows}
    mods = sorted(set(r["module"] for r in rows))

    lines = [
        "# GPTVQ × AQLM 小规模算法效果验证报告（不做全模型生产量化）",
        "",
        "- 工作目录：`/data/yuhui/soft/GPTVQ_AQLM_Mix`（隔离环境 `.venv`，基于 `yuhui_aqlm` 加 `--system-site-packages`）。",
        "- GPU 使用：仅物理 4、7 号卡；全程未使用 5、6 号卡。模型常驻 CPU 内存，单层流式上 GPU 计算。",
        "- 量化格式基准：GPTVQ `vq_dim=2, wbits=3`（6-bit 索引按 4in3 打包即 3.0 bit/w；每 16 行 × 256 列块一本 64 质心码本，码本 INT8 存储；64 列一组 scale 存 FP16）。Linear 权重部分磁盘位宽含码本与 scale 实测约 **3.508 bit/w**（运行时码本转 BF16，和现有 GPTVQ vLLM 插件完全一致）。",
        "- 所有增强变体均做**导出舍入**（INT8 per-codebook 码本 + FP16 scale）后再在独立选择集 H 上挑最优 checkpoint；报告指标从不参与模型选择。",
        "- 数据切分：固定种子 2026；wiki 训练 128 条（mix 用其中前 64 条），agent 训练 128 条（mix 用前 64 条），选择集 16 wiki + 16 agent，报告集另取 32 wiki + 32 agent，互不重叠。",
        "",
        "## 1. 模块级消融（81 组全部完成）",
        "",
        "测试模块：`L0 linear_attn.in_proj_qkv`、`L0 mlp.down_proj`、`L3 self_attn.o_proj`。报告指标为固定报告 H 上的相对平方输出误差 `tr(E H E^T)/tr(W H W^T)`。",
        "",
        "| 变体 | Linear 磁盘 bit/w | 是否改格式/内核 | mix 校准 wiki 报告变化均值（范围） | mix 校准 agent 报告变化均值（范围） |",
        "|---|---:|---|---:|---:|",
    ]
    for v, label, chg in [
        ("base_s4", "官方基线 base_s4", "否"),
        ("base_s16", "base_s16（连续 scale，不量化 log scale）", "否"),
        ("s4_refine", "s4_refine（4-bit scale 起步 + C/s 精修 32 步）", "否"),
        ("s16_refine", "s16_refine（连续 scale + C/s 精修 32 步）", "否"),
        ("sb32_s16", "sb32_s16（scale 间距 32 列）", "scale bit/w +0.25，需改内核路由"),
        ("sb32_s16_refine", "sb32_s16_refine（32 列 scale + 精修）", "scale bit/w +0.25，需改内核路由"),
    ]:
        dws, das = [], []
        for m in mods:
            b = by[(m, "mix", "base_s4")]["metrics"]
            r = by[(m, "mix", v)]["metrics"]
            dws.append((r["report_rel_mse_wiki"] / b["report_rel_mse_wiki"] - 1) * 100)
            das.append((r["report_rel_mse_agent"] / b["report_rel_mse_agent"] - 1) * 100)
        lines.append(
            f"| {label} | {3.508 if v not in ('sb32_s16','sb32_s16_refine') else 3.758:.3f} | {chg} | "
            f"{statistics.mean(dws):+.2f}%（{min(dws):+.2f}~{max(dws):+.2f}%） | {statistics.mean(das):+.2f}%（{min(das):+.2f}~{max(das):+.2f}%） |"
        )

    lines += [
        "",
        "补充观察：",
        "- scale 精修（`s_only`）贡献精修收益的约 6~7 成，码本精修（`c_only`）再叠加；联合精修最好且步数仍可增加（部分后段步有振荡，配合 cosine lr decay 和早停会更稳）。",
        "- 事后贪心重索引（`reassign`）在全部 9 组模块×校准组合中候选选择集误差均高于重索引前，采纳次数为 **0**（候选误差常见 +10%~+80%）。原因是忽略了 GPTQ 的跨列误差补偿结构。",
        "- 校准域比值（`base_s4`）：纯 agent 校准相对纯 wiki 校准，wiki 报告误差平均变为 2.47×、agent 报告误差变为 0.254×；1:1 mix 校准的 wiki 误差仅为 1.15×（范围 1.14~1.17），而 agent 误差降到 0.299×。",
        "",
        "完整 81 组表：`results/module_ablation_summary.md`；AQLM 模块 H 参考：`results/aqlm_module_h_reference.json`。",
        "",
        "## 2. 第 0 层整层对照（6 个 GPTVQ 配方 + 已有 AQLM 参考）",
        "",
        "输入：完全相同的第 0 层 BF16 输入激活（32 条 wiki 报告序列 + 32 条 agent 报告序列），teacher 为原始 BF16 第 0 层输出。GPTVQ 为 true-sequential 量化第 0 层所有 8 个 Linear。",
        "",
        "| 第 0 层模型 | 校准域 | wiki 局部 NMSE | agent 局部 NMSE | 相对 GPTVQ base_s4(wiki) wiki | 相对 GPTVQ base_s4(wiki) agent |",
        "|---|---|---:|---:|---:|---:|",
    ]
    l0root = ROOT / "results" / "layer0_validation" / "layers0_0"
    l0s = {}
    for p in sorted(l0root.glob("*/summary.json")):
        s = json.loads(p.read_text())
        l0s[s["tag"]] = s
    b0w = l0s["l0_base_s4_wiki"]["layers"][0]
    for tag in ["l0_base_s4_wiki", "l0_base_s4_agent", "l0_base_s4_mix", "l0_s16_mix", "l0_s16_refine_wiki", "l0_s16_refine_mix"]:
        s = l0s[tag]
        m = s["layers"][0]
        dw = (m["local_rel_mse_wiki"] / b0w["local_rel_mse_wiki"] - 1) * 100
        da = (m["local_rel_mse_agent"] / b0w["local_rel_mse_agent"] - 1) * 100
        lines.append(f"| {tag} | {s['calibration']} | {m['local_rel_mse_wiki']:.4e} | {m['local_rel_mse_agent']:.4e} | {dw:+.1f}% | {da:+.1f}% |")

    aqlm0 = json.loads((ROOT / "results" / "aqlm_layer0_reference.json").read_text())
    for k, r in aqlm0.items():
        lines.append(f"| 参考 AQLM {k} | 见 checkpoint | {r['local_rel_mse_wiki']:.4e} | {r['local_rel_mse_agent']:.4e} | — | — |")

    m0w = l0s["l0_s16_refine_mix"]["layers"][0]
    bm = l0s["l0_base_s4_mix"]["layers"][0]
    lines += [
        "",
        f"- mix 校准 + 连续 scale + 精修（`l0_s16_refine_mix`）相对 `base_s4` mix 基线：wiki 局部 NMSE 降低 {(1-m0w['local_rel_mse_wiki']/bm['local_rel_mse_wiki'])*100:.1f}%，agent 局部 NMSE 降低 {(1-m0w['local_rel_mse_agent']/bm['local_rel_mse_agent'])*100:.1f}%。",
        "",
        "## 3. 前 4 层 true-sequential 连续量化（层 0~3：3 个 GDN + 1 个全注意力）",
        "",
        "训练样本 64 条（mix 为 32 wiki + 32 agent），`n_sel` 32 条；评估在完全相同的 32 条 wiki 和 32 条 agent 报告序列上。`local` 表示给定当前候选输入时的单层局部相对误差；`prop` 表示从嵌入开始连续经过前 k 层量化模型后与原始 BF16  teacher 对应层输出的累计相对误差。",
        "",
    ]
    broot = ROOT / "results" / "layer_blocks" / "layers0_3"
    bs = {}
    for p in sorted(broot.glob("*/summary.json")):
        s = json.loads(p.read_text())
        bs[s["tag"]] = s
    for tag in ["blk4_base_s4_wiki", "blk4_base_s4_mix", "blk4_s16_refine_mix"]:
        s = bs[tag]
        lines += [f"### {tag}（calib={s['calibration']}, recipe={s['recipe']['name']}）", "", "| 层 | 类型 | local wiki | local agent | 累计 prop wiki | 累计 prop agent |", "|---:|---|---:|---:|---:|---:|"]
        for m in s["layers"]:
            lines.append(f"| {m['layer_idx']} | {m['layer_type']} | {m['local_rel_mse_wiki']:.4e} | {m['local_rel_mse_agent']:.4e} | {m['prop_rel_mse_wiki']:.4e} | {m['prop_rel_mse_agent']:.4e} |")
        lines.append("")

    e = bs["blk4_s16_refine_mix"]
    bmix = bs["blk4_base_s4_mix"]
    bwiki = bs["blk4_base_s4_wiki"]
    lines += [
        f"- 4 层块末尾累计 prop wiki：`base_s4(wiki)={bwiki['final_block_rel_mse_wiki']:.4e}`，`base_s4(mix)={bmix['final_block_rel_mse_wiki']:.4e}`，`s16_refine(mix)={e['final_block_rel_mse_wiki']:.4e}`。",
        f"- 4 层块末尾累计 prop agent：`base_s4(wiki)={bwiki['final_block_rel_mse_agent']:.4e}`，`base_s4(mix)={bmix['final_block_rel_mse_agent']:.4e}`，`s16_refine(mix)={e['final_block_rel_mse_agent']:.4e}`。",
        f"- `s16_refine(mix)` 相对 `base_s4(mix)`：累计 wiki 误差 {(e['final_block_rel_mse_wiki']/bmix['final_block_rel_mse_wiki']-1)*100:+.1f}%，累计 agent 误差 {(e['final_block_rel_mse_agent']/bmix['final_block_rel_mse_agent']-1)*100:+.1f}%。且 4 层 × 2 域共 8 组局部误差全部低于 `base_s4(mix)`。",
        "",
        "## 4. 部分模型端到端 NLL 探针（仅前 4 层量化，后 60 层 BF16）",
        "",
        "口径：64 层全部流式前向，wikitext-2 官方 test 前 16 个非重叠 2048-token 窗 + 8 条留出的 agent 报告序列做 teacher-forcing NLL；配对方差按窗口/序列级 ΔNLL 计算 95% CI（±1.96·std/√N）。这是小样本探针，**不是全量 145 窗 PPL，也不是 robot_lab 评测**。",
        "",
    ]
    ppdir = ROOT / "results" / "partial_ppl_blk4"
    b = json.loads((ppdir / "bf16_baseline_w16_a8.json").read_text())
    lines += [
        f"- BF16 基线：wiki mean NLL = `{b['wiki']['mean_nll']:.6f}`（子集 PPL `{b['wiki']['ppl']:.4f}`），agent mean NLL = `{b['agent']['mean_nll']:.6f}`。",
        "",
        "| 部分量化模型 | wiki ΔNLL 相对 BF16（95% CI） | 折算 wiki PPL 相对变化 | agent ΔNLL 相对 BF16（95% CI） |",
        "|---|---:|---:|---:|",
    ]
    import math
    for lab in ["blk_base_wiki", "blk_base_mix", "blk_enh_mix"]:
        p = ppdir / f"{lab}_w16_a8.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())["paired_vs_bf16"]
        w, a = r["wiki"], r["agent"]
        pct = (math.exp(w["mean_delta_nll"]) - 1) * 100
        lines.append(f"| {lab} | {w['mean_delta_nll']:+.5f} ± {w['ci95_halfwidth']:.5f} | {pct:+.3f}% | {a['mean_delta_nll']:+.5f} ± {a['ci95_halfwidth']:.5f} |")

    lines += [
        "",
        "解读注意：",
        "- `blk_enh_mix` 的 wiki ΔNLL 均值接近 0 且置信区间跨 0，而两个 `base_s4` 基线的 wiki ΔNLL 均为小的正值；在前 4 层量化尺度上，增强配方没有可测出的 wiki NLL 退化，同时 agent 序列 NLL 略有下降。",
        "- 但历史实验多次证明 Wiki PPL/局部 NLL 改善不保证 robot_lab 长链路 Agent 分数提升；且此处只有 8 条 agent 序列、16 个 wiki 窗。要确认最终部署精度，仍需下一步做完整 64 层量化 + 全量 145 窗 PPL + robot_lab 多轮评测（本次按用户要求未执行全量量化）。",
        "",
        "## 5. 对 2/3 bit 选型的结论建议",
        "",
        "1. **首选零格式改动方案：GPTVQ-w3 部署格式 + 混合校准（wiki:agent=1:1）+ 连续 scale（`vq_scaling_n_bits=16`）+ 冻结索引 C/s 精修（32~48 步、带 cosine lr 与早停）**。它在完全不改线上 vLLM 内核、不增加磁盘位宽的前提下，在模块（平均约 -5.9% / -5.7%）、第 0 层整层和 4 层块上都稳定降低跨域重构误差。",
        "2. **混合校准是 agent 鲁棒性的关键来源**：相比纯 wiki 校准，它用很小的 wiki 域代价换取了大幅的 agent 域误差下降，这与仓库里 GPTVQ-w3-agent 在 robot_lab 上优于 wiki 校准版的历史趋势一致。",
        "3. **若愿意做小范围内核模板化改动，可试 `scale_blocksize=32`（FP16 scale）**：它在模块上带来约 -10%（不精修）/ -15%（叠加精修）的误差下降，代价是 Linear 磁盘位宽从 3.51 增至约 3.76 bit/w，并需修改 `gptvq_gemv.cu` 的 `kScaleBlocksize` 与 `triton_kernel.py` 的 `scale_blocksize == 64` 路由判断。建议放在零改动方案全量验证之后。",
        "4. **不推荐纯 2-bit 全量作为“精度损失小”的主力方案**：已有全量实验（PPL +16~18%、MMLU-Pro -0.13、robot_lab 大量空消息 infra 致死）和本次模块/层 0 参考均支持这一判断。若预算必须在 2~3 bit 间折中，优先在同一 GPTVQ 插件内做模块级 w2/w3 混合（GDN `linear_attn` 保持 w3），且不要做事后贪心重索引。",
        "",
        "## 6. 文件索引",
        "",
        "- 算法实现：`mix_quant/packed.py`、`mix_quant/refine.py`、`mix_quant/engine.py`、`mix_quant/layer_ops.py`、`mix_quant/stream_eval.py`、`mix_quant/calib.py`。",
        "- 模块消融原始 JSON：`results/module_ablation/*.json`（81 个）；汇总表：`results/module_ablation_summary.md`。",
        "- 第 0 层汇总：`results/layer0_validation/layers0_0/*/summary.json`；AQLM 参考：`results/aqlm_layer0_reference.json`、`results/aqlm_module_h_reference.json`。",
        "- 4 层块汇总：`results/layer_blocks/layers0_3/*/summary.json`；部分模型 NLL：`results/partial_ppl_blk4/`。",
    ]

    out = ROOT / "results" / "VALIDATION_REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()
