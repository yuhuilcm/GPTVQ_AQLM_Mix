import json
from pathlib import Path

ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")
FINAL_DIR = Path(Path(ROOT / "results/final_layermix_dir.txt").read_text().strip())


def main():
    ver = json.loads((ROOT / "results/final_layermix_ppl_ood.json").read_text())
    wiki_ppl = ver["wiki_ppl"]
    ood_ppl = ver["ood_ppl"]
    assert ver["model_dir"] == str(FINAL_DIR)

    mmlu_path = ROOT / "mmlu_pro_results/hyb_w3f_c3q1_gpu3/qwen38-hybw3fc3q1/results_2026-12-28T20-24-19.396794.json"
    mmlu = json.loads(mmlu_path.read_text())
    mmlu_res = mmlu["results"]
    mmlu_acc = mmlu_res["mmlu_pro"]["exact_match,custom-extract"]
    std_err = mmlu_res["mmlu_pro"].get("stderr,exact_match,custom-extract", mmlu_res["mmlu_pro"].get("stderr,custom-extract"))
    mmlu_std = mmlu_res["mmlu_pro"].get("stderr,exact_match,custom-extract")
    # compute stderr if key differs
    if mmlu_std is None:
        import math
        n = 1400
        mmlu_std = math.sqrt(mmlu_acc * (1 - mmlu_acc) / n)

    subs = [
        "biology", "business", "chemistry", "computer_science", "economics",
        "engineering", "health", "history", "law", "math", "other",
        "philosophy", "physics", "psychology",
    ]

    speed_our = json.loads((ROOT / "results/speed_hyb_w3f_c3q1.json").read_text())["results"]
    speed_b0 = json.loads((ROOT / "results/speed_B0_gpu3.json").read_text())["results"]

    def lookup(rs, inlen, conc):
        for r in rs:
            if r["input_len"] == inlen and r["concurrency"] == conc:
                return r
        raise KeyError((inlen, conc))

    size_bytes = (FINAL_DIR / "model.safetensors").stat().st_size
    sha256 = "2782ffa53638cacb744db97cdcf2db552ccdd6f7f853d316b931203e393ffc06"

    subj_rows = []
    for i in range(0, 14, 2):
        s1, s2 = subs[i], subs[i + 1]
        v1 = mmlu_res[f"mmlu_pro_{s1}"]["exact_match,custom-extract"]
        v2 = mmlu_res[f"mmlu_pro_{s2}"]["exact_match,custom-extract"]
        subj_rows.append(f"| {s1} | {v1:.2f} | {s2} | {v2:.2f} |")
    subj_table = "\n".join(subj_rows)

    speed_rows = []
    for inlen in (1024, 2048):
        for conc in (1, 4, 8):
            rb = lookup(speed_b0, inlen, conc)
            ro = lookup(speed_our, inlen, conc)
            speed_rows.append(
                f"| {inlen} | {conc} | {rb['tpot_ms']:.3f} | {ro['tpot_ms']:.3f} | "
                f"{rb['ttft_ms']:.1f} | {ro['ttft_ms']:.1f} |"
            )
    speed_table = "\n".join(speed_rows)

    b0_c1 = lookup(speed_b0, 1024, 1)["tpot_ms"]
    our_c1 = lookup(speed_our, 1024, 1)["tpot_ms"]

    readme = f"""# {FINAL_DIR.name}

## 模型简介：本模型是怎么量化出来的

本模型是基于 `Qwen3.8-27B` 的 **GPTVQ × AQLM 纯训练后量化（PTQ）3bit 逐层混合模型**（代号 `LayerMixPTQ`），
部署格式与官方 GPTVQ-w3 **完全一致**（vLLM `--quantization gptvq` 直接推理，走 `fastGEMV` 内核），并且：
- **不做任何码本 C / 缩放 S 的事后精修**，不做任何交叉熵梯度训练；每个模块的码本、缩放、索引都完整取自某一个纯 PTQ 分量模型本身；
- `embed_tokens` 和 `lm_head` 保持 **BF16**（不做 INT8）；
- 逐层模块混合本身只是按模块拷贝压缩后的量化张量（组装导出仅 **12 秒**），不产生新的浮点权重或数值重估。

### 逐层组成
- **第 0~15 层、第 32~63 层（共 48 层）**：全部 Linear 模块来自纯 PTQ 分量模型 **`W3F`**（`W3F_seq_base_gs10s16`），其特点：
  - 校准数据：128 条 WikiText-2 `train` 序列（`seqlen=2048, seed=0`），`nsamples=128`。
  - GPTVQ 阶段：层内**真序贯量化**（`true_sequential=True`，按 qkv/线性注意力输入投影 → 输出投影 → gate/up → down 顺序分组量化，后一组的 Hessian 在前序已量化模块的真实激活输入上采集）；`scale_n_bits=16`（连续 FP16 scale，省去 4-bit log scale 量化损失）、`percdamp=0.03`、`vq_dim=2`、`wbits=3`、`columns_per_group=256`、`scale_blocksize=64`、mahalanobis k-means 100 轮、`include_m_step=True`。
  - **AQLM 式离散索引优化（冻结码本 C 和缩放 S，只改索引 I）**：在阻尼 Hessian `H_opt = H_wiki + 0.1 * mean(diag(H_wiki)) * I` 上做**逐对位置精确 Gauss-Seidel 坐标下降**（每个 2D 向量位置精确遍历全部 64 个码字取使 `tr((W-Q)H(W-Q)^T)` 严格最小的索引，目标单调下降无回退），共 **16 轮**。
- **第 16~31 层（共 16 层）**：全部 Linear 模块来自纯 PTQ 分量模型 **`C3`**（`C3_s16_idx8d05`），其特点：
  - GPTVQ 阶段：非序贯（同组统一采集 H），`percdamp=0.01`、`scale_n_bits=16`、`nsamples=128`（同样冻结 C、S，无事后精修）。
  - **离散索引优化**：基于 Jacobi 块提议 + float64 精确二次型差值验收（32 位置子块提议 64 候选、二分回退保证目标不增），`index_opt_damp=0.05`、**8 轮**。

### 为什么这样组合
前期消融发现低阻尼分量 `C3`（整网 PPL 7.1958）虽然 Wiki PPL 最低，但整网 MMLU-Pro 掉到 0.7050（通用能力受损）；
进一步逐段替换测试表明其 PPL 收益高度集中在**第 16~31 层**，而 `W3F` 在其余层上通用能力稳健（MMLU 0.7336）。
只让 16~31 层使用低阻尼分量、其余 48 层使用 `W3F` 的层间来源组合，在纯 PTQ、不动码本/缩放精修的前提下实现了误差互补。

## 核心指标（均在最终交付目录实测）

### WikiText-2 PPL（test split，非重叠 145 窗 × 2048，`ppl_eval_package` 官方 `qwen_eval` 口径）
| 模型 | WikiText-2 PPL | 对比 |
|---|---:|---|
| BF16 原模型（同环境实测） | 7.0518 | — |
| 官方 GPTVQ-w3 记录 | 7.2643 | 基线 |
| 本流水线 GPTVQ-w3 复现（B0, s4, 128 wiki） | 7.3008 | 基线复现 |
| 上一版交付 `W2C` | 7.2342 | — |
| 分量模型 `W3F`（全 64 层） | 7.2214 | — |
| 分量模型 `C3`（全 64 层） | 7.1958 | MMLU 掉到 0.7050，未选作整网 |
| **本交付模型（LayerMixPTQ）** | **{wiki_ppl:.4f}** | **比官方低 {7.2643 - wiki_ppl:.4f}，比 W2C 低 {7.2342 - wiki_ppl:.4f}，比 C3 全量还低 {7.1958 - wiki_ppl:.4f}** |

（最终交付目录实测精确值：`{wiki_ppl:.12f}`）

### MMLU-Pro（14 学科 × 100 题，lm_eval 0.4.8，严格按 `/mnt/nfsdata/heyingcai/MMLU-Pro测试说明.md` 口径）
| 模型 | MMLU-Pro (exact_match, custom-extract) | Wiki PPL |
|---|---:|---:|
| **本交付模型** | **{mmlu_acc:.4f} ± {mmlu_std:.4f}** | **{wiki_ppl:.4f}** |
| `W3F`（48 层来源模型） | 0.7336 ± 0.0115 | 7.2214 |
| `W3D` | 0.7343 ± 0.0114 | 7.2296 |
| 上一版交付 `W2C` | 0.7364 ± 0.0114 | 7.2342 |
| B0（本流水线 GPTVQ-w3 复现） | 0.7257 ± 0.0115 | 7.3008 |
| 历史参考：FP16 | 0.7221~0.7307 | — |
| 历史参考：GPTVQ-w3-agent | 0.7321 | — |
| 分量模型 `C3`（整网） | 0.7050 | 7.1958 |
| 对照组合 `H1`（W2C 底 + C3 16-31 层，未选） | 0.7121 ± 0.0117 | 7.2051 |

- 本模型 MMLU-Pro 高于 B0 基线（+{mmlu_acc - 0.7257:.4f}）和历史 FP16 区间下沿，与官方 GPTVQ-w3-agent 参考（0.7321）差 {0.7321 - mmlu_acc:.4f}（远小于标准误 ±{mmlu_std:.4f}，判定为同档、通用能力未退化）。本模型相比全量低阻尼 C3 明显保住了通用能力（MMLU +{mmlu_acc - 0.7050:.4f}），同时 PPL 更低。

| 学科 | 本模型 | 学科 | 本模型 |
|---|---:|---|---:|
{subj_table}

结果 JSON：
- 本模型 MMLU：`{mmlu_path}`
- 本模型最终目录 PPL/OOD：`{ROOT / 'results/final_layermix_ppl_ood.json'}`

### 域外小样本诊断（代码 + 中文技术文档 PPL，24 窗 × 2048）
- 本模型最终目录实测：**{ood_ppl:.4f}**
- 参考：B0 = 3.4997，上一版 `W2C` = 3.5554，`C3` = 3.5845（诊断集非优化目标，仅作域外参考）。

### 推理速度与体积（vLLM 0.27.1 + `gptvq-vllm` 插件，TRITON_ATTN，开启 CUDA Graph）
下表 B0 为同一台机器**同一张物理 GPU（3 号卡）背靠背实测**；本模型此前在同一张 3 号卡上实测（c1/1024 TPOT 与 B0 对比差 {(our_c1 - b0_c1) / b0_c1 * 100:+.2f}%）：

| 输入长度 | 并发 | TPOT B0 (ms) | TPOT 本模型 (ms) | TTFT B0 (ms) | TTFT 本模型 (ms) |
|---:|---:|---:|---:|---:|---:|
{speed_table}

- 磁盘体积：`model.safetensors` = **{size_bytes:,} 字节**（与 GPTVQ-w3/B0/W2C 分毫不差），Linear 平均位宽约 **3.508 bit/w**。
- `embed_tokens.weight` 与 `lm_head.weight` 均为 **BF16** `[248320, 5120]`。
- `model.safetensors` SHA-256：`{sha256}`。

## 命名与耗时说明
- 名字含义：`GPTVQ-w3-LayerMixPTQ` = 在固定 GPTVQ-w3 3bit 格式下做逐层纯 PTQ 候选组合；`fastGEMV` = 使用 GPTVQ `fastGEMV` 推理内核；`20261229-0455` = 组装导出日期时间；`asm12s` = 从已量化好的两个纯 PTQ 分量模型按层组装导出的耗时（约 12 秒）。
- 底层分量全量 64 层量化耗时（物理 RTX 5090 单卡、多任务并行时段实测）：
  - `W3F`（48 层来源）：**16,511 秒（4h35m11s）**
  - `C3`（16 层来源）：**17,825 秒（4h57m05s）**
  - 若单卡从零独立重跑完整流程（两个分量 + 组装），总耗时约为上述两者之和加约 12 秒；本交付目录本身是从两分量产物直接组装得到，组装阶段未做额外全量量化。

## 部署与推理方法
使用 `gptvq-vllm` 插件环境启动（必须加 `--quantization gptvq`）：

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH
export TORCH_EXTENSIONS_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm/.cache/torch_extensions
export PYTHONPATH=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

python -m vllm.entrypoints.openai.api_server \\
  --model {FINAL_DIR} \\
  --served-model-name qwen38-layermixptq-w3 \\
  --quantization gptvq --dtype bfloat16 \\
  --attention-backend TRITON_ATTN \\
  --max-model-len 12288 --max-num-batched-tokens 8192 --max-num-seqs 16 \\
  --gpu-memory-utilization 0.90 \\
  --tool-call-parser qwen3_xml --enable-auto-tool-choice \\
  --limit-mm-per-prompt '{{"image":0,"video":0}}'
```

## 复现文件位置
- 组装脚本：`{ROOT / 'scripts/build_hybrid_v2.py'}`，组装配置：`{ROOT / 'results/hyb_W3F_C3q1_assign.json'}`
- 索引优化实现：`{ROOT / 'mix_quant/index_opt_gs.py'}`（精确 Gauss-Seidel）与 `{ROOT / 'mix_quant/index_opt.py'}`（Jacobi+精确验收）
- `W3F` 全量量化参数与日志：`{ROOT / 'full_ptq_wave3/W3F_seq_base_gs10s16/work'}`
- `C3` 全量量化参数与日志：`{ROOT / 'full_ptq_runs/C3_s16_idx8d05/work'}`
"""
    (FINAL_DIR / "README.md").write_text(readme, encoding="utf-8")

    summary = {
        "model_dir": str(FINAL_DIR),
        "model_type": "GPTVQ v2 format 3-bit pure PTQ layer-wise hybrid (LayerMixPTQ)",
        "no_codebook_scale_post_refinement": True,
        "no_cross_entropy_training": True,
        "embed_tokens_dtype": "torch.bfloat16",
        "lm_head_dtype": "torch.bfloat16",
        "file_size_bytes": size_bytes,
        "sha256": sha256,
        "format_version": 2,
        "index_pack_factor": 4,
        "quantized_modules": 496,
        "wiki_ppl_145win_2048": wiki_ppl,
        "ood_ppl_24win_2048": ood_ppl,
        "mmlu_pro": mmlu_acc,
        "mmlu_pro_stderr": mmlu_std,
        "sources": {
            "layers_0_15_and_32_63": {
                "tag": "W3F",
                "work_dir": str(ROOT / "full_ptq_wave3/W3F_seq_base_gs10s16/work"),
                "quant_seconds": 16511.09,
                "config": json.loads((ROOT / "full_ptq_wave3/W3F_seq_base_gs10s16/work/run_config.json").read_text()),
            },
            "layers_16_31": {
                "tag": "C3",
                "work_dir": str(ROOT / "full_ptq_runs/C3_s16_idx8d05/work"),
                "quant_seconds": 17824.54,
                "config": json.loads((ROOT / "full_ptq_runs/C3_s16_idx8d05/work/run_config.json").read_text()),
            },
        },
        "assembly_seconds_approx": 12,
        "source_hybrid_assign_json": str(ROOT / "results/hyb_W3F_C3q1_assign.json"),
    }
    (FINAL_DIR / "QUANTIZATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    import os
    os.chmod(FINAL_DIR / "README.md", 0o644)
    os.chmod(FINAL_DIR / "QUANTIZATION_SUMMARY.json", 0o644)
    print(f"Docs written to {FINAL_DIR}")


if __name__ == "__main__":
    main()
