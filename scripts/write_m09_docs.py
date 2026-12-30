import glob
import json
import os
from pathlib import Path

ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")
FINAL_DIR = Path((ROOT / "results/final_m09_dir.txt").read_text().strip())


def lookup(rs, inlen, conc):
    for r in rs:
        if r["input_len"] == inlen and r["concurrency"] == conc:
            return r
    raise KeyError((inlen, conc))


def main():
    ver = json.loads((ROOT / "results/final_m09_ppl_ood.json").read_text())
    assert ver["model_dir"] == str(FINAL_DIR), ver
    wiki_ppl = ver["wiki_ppl"]
    ood_ppl = ver["ood_ppl"]

    mmlu_path = Path(glob.glob(str(ROOT / "mmlu_pro_results/hyb_m09_m/*/results_*.json"))[0])
    mmlu_res = json.loads(mmlu_path.read_text())["results"]
    mmlu_acc = mmlu_res["mmlu_pro"]["exact_match,custom-extract"]
    mmlu_std = mmlu_res["mmlu_pro"]["exact_match_stderr,custom-extract"]

    sp_our = json.loads((ROOT / "results/speed_final_m09_gpu1.json").read_text())["results"]
    sp_b0 = json.loads((ROOT / "results/speed_B0_b2b_final_m09_gpu1.json").read_text())["results"]

    size_bytes = (FINAL_DIR / "model.safetensors").stat().st_size
    sha256 = (FINAL_DIR / "SHA256SUMS.txt").read_text().split()[0]

    subs = [
        "biology", "business", "chemistry", "computer_science", "economics",
        "engineering", "health", "history", "law", "math", "other",
        "philosophy", "physics", "psychology",
    ]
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
            rb = lookup(sp_b0, inlen, conc)
            ro = lookup(sp_our, inlen, conc)
            speed_rows.append(
                f"| {inlen} | {conc} | {rb['tpot_ms']:.3f} | {ro['tpot_ms']:.3f} | "
                f"{(ro['tpot_ms'] - rb['tpot_ms']) / rb['tpot_ms'] * 100:+.2f}% | "
                f"{rb['ttft_ms']:.1f} | {ro['ttft_ms']:.1f} |"
            )
    speed_table = "\n".join(speed_rows)
    b0_c1 = lookup(sp_b0, 1024, 1)["tpot_ms"]
    our_c1 = lookup(sp_our, 1024, 1)["tpot_ms"]

    readme = f"""# {FINAL_DIR.name}

## 模型简介：本模型是怎么量化出来的

本模型是基于 `Qwen3.8-27B` 的 **GPTVQ × AQLM 纯训练后量化（PTQ）模块级配方混合模型**（内部候选代号 `M09`），
部署格式与官方 GPTVQ-w3 **完全一致**（GPTVQ v2 格式，`format_version=2`、`index_pack_factor=4`、`vq_dim=2`、`n_centroids=64`，vLLM 加 `--quantization gptvq` 直接走 `fastGEMV` 内核推理）：

- **不做任何码本 C / 缩放 S 的事后精修**，不做任何交叉熵梯度训练；每个 Linear 模块的码本、缩放、索引都**原样拷贝**自某一个纯 PTQ 全量分量模型；
- `embed_tokens` 和 `lm_head` 保持 **BF16**（未做 INT8）；
- 组装本身只是按规则拷贝压缩后的 safetensors 张量，耗时约 **12 秒**，不改变任何数值、不增加任何参数或计算量，因此**体积与推理速度与 GPTVQ-w3 完全同档**。

### 精确拼装规则（由 `build_hybrid_v2.py` 按 `results/hyb_M09_assign.json` 执行）
以全量分量 **`W4A`** 为底座（`default`），依次覆盖：
1. **全 64 层的注意力/线性注意力模块**（模块名含 `linear_attn` 或 `self_attn`，含 QKV/输入投影、门控投影、输出投影等）：全部取分量 **`W3F`**；
2. **第 16~31 层（共 16 层）的全部 Linear 模块**（含注意力与 MLP）：全部取分量 **`C3`**（覆盖第 1 条中这 16 层的注意力）。

因此最终来源分布为：
- **第 0~15、32~63 层（48 层）**：注意力类模块来自 `W3F`，MLP（`gate_proj`/`up_proj`/`down_proj`）来自 `W4A`；
- **第 16~31 层（16 层）**：全部 Linear 模块来自 `C3`。
- 全模型共 **496 个量化 Linear 模块**，与官方 GPTVQ-w3 量化模块范围完全一致。

### 三个底层纯 PTQ 分量模型的量化方法
公共设置：GPTVQ 初始化（Mahalanobis k-means 100 轮、`include_m_step=True`、Hessian 加权查表）、`wbits=3`、`vq_dim=2`、`groupsize=4096`、`columns_per_group=256`、`scale_blocksize=64`、码字 8bit 量化、WikiText-2 train 校准序列（`seqlen=2048, seed=0`）、**`refine_steps=0`（无 C/S 精修）**。冻结 C、S 后做的**离散索引优化**只重选每个 2 维向量的质心索引，使二次型重建误差 `tr((W-Q)H(W-Q)^T)` 单调下降，属于 AQLM 式离散坐标优化，不更新码本或缩放。

| 分量 | 校准样本 | 层内序贯 | `percdamp` | `scale_n_bits` | 索引优化（冻结 C/S） | 全量耗时（单卡 RTX 5090） |
|---|---:|---|---:|---:|---|---|
| **W4A**（MLP 底座） | 256 | **真序贯** `true_sequential=True` | 0.025 | 16 | 精确 **Gauss-Seidel** 12 轮，damp 0.06 | 16,686 秒（4h38m06s） |
| **W3F**（注意力来源） | 128 | **真序贯** `true_sequential=True` | 0.03 | 16 | 精确 **Gauss-Seidel** 16 轮，damp 0.1 | 16,511 秒（4h35m11s） |
| **C3**（16~31 层来源） | 128 | 非序贯 `False` | 0.01 | 16 | **Jacobi** 提议 + float64 精确二次型差值验收 8 轮，damp 0.05 | 17,825 秒（4h57m05s） |

注：`scale_n_bits=16` 指码本学习时的缩放约束精度，导出的 scale 统一按 FP16 存储（`scale_blocksize=64`）。`true_sequential=True` 表示层内按模块执行顺序依次量化，并让后续模块的 Hessian 在前序模块已量化后的真实激活上采集，从而减少层内误差累积。

### 为什么这样组合
- 单分量各有短板：`W3F` 低 PPL（整网 7.2214）但 MMLU 一般；`W4A` 通用能力最强（整网 MMLU-Pro 0.7443、OOD PPL 3.5416）但整网 Wiki PPL 偏高（7.2651）；低阻尼 `C3` 在 16~31 层降 Wiki PPL 极有效，但整网使用会把 MMLU-Pro 拉到 0.7050。
- 把三者按“注意力用 W3F、MLP 底座用 W4A、中段 16 层用 C3”混合后，在**不改体积、不改推理 kernel**的前提下同时拿到最低 Wiki PPL 和不退化的 MMLU-Pro。
- 本模型同时经过了同批另外 3 个混合候选的对比筛选（见下表 M08 / M10 / M01）。

## 核心指标（本模型均在最终交付目录实测）

### WikiText-2 PPL（test split，非重叠 145 窗 × 2048，`ppl_eval_package` 官方 `qwen_eval` 口径）
| 模型 | WikiText-2 PPL | 说明 |
|---|---:|---|
| BF16 原模型（同环境实测） | 7.0518 | 未量化上界参考 |
| 官方 GPTVQ-w3 记录 | 7.2643 | 对标基线 |
| 本流水线 GPTVQ-w3 复现 B0（s4, 128 wiki, BF16 embed） | 7.3008 | 同流水线基线 |
| 上一版交付 `LayerMixPTQ`（W3F+C3） | 7.1803 | 上一版 |
| **本交付模型（M09）** | **{wiki_ppl:.4f}** | **比官方 GPTVQ-w3 低 {7.2643 - wiki_ppl:.4f}，比上一版低 {7.18026495 - wiki_ppl:.4f}** |

最终目录实测精确值：`{wiki_ppl:.15f}`。

### MMLU-Pro（14 学科 × 100 题 = 1400 题，lm_eval `exact_match, custom-extract`，严格按 `/mnt/nfsdata/heyingcai/MMLU-Pro测试说明.md`）
| 模型 | Wiki PPL | MMLU-Pro | 标准误 |
|---|---:|---:|---:|
| **本交付模型（M09）** | **{wiki_ppl:.4f}** | **{mmlu_acc:.4f}** | **± {mmlu_std:.4f}** |
| 同批候选 M08（PPL 7.1741） | 7.1741 | 0.7350 | ± 0.0115 |
| 同批候选 M10（PPL 7.1768） | 7.1768 | 0.7350 | ± 0.0114 |
| 同批候选 M01（PPL 7.1826） | 7.1826 | 0.7371 | ± 0.0115 |
| 上一版交付 `LayerMixPTQ` | 7.1803 | 0.7286 | ± 0.0116 |
| 本流水线基线 B0 | 7.3008 | 0.7257 | ± 0.0115 |
| 分量 `W4A`（整网） | 7.2651 | 0.7443 | — |
| 分量 `W3F`（整网） | 7.2214 | 0.7336 | ± 0.0115 |
| 分量 `C3`（整网） | 7.1958 | 0.7050 | — |
| 历史参考：GPTVQ-w3-agent | — | 0.7321 | — |
| 历史参考：FP16 | 7.0518（BF16） | 0.7221~0.7307 | — |

说明：M09 的 MMLU-Pro 与 M08/M10 的差异（0.7321 vs 0.7350，约 4 题）远小于标准误（±0.0114），属于统计噪声内同档；选择 M09 是因为它在 MMLU 不低于基线、且不低于历史 GPTVQ-w3 参考（0.73214 对 0.7321）的同时 Wiki PPL 最低、OOD 也更好。

| 学科 | 本模型 | 学科 | 本模型 |
|---|---:|---|---:|
{subj_table}

### 域外小样本诊断 OOD PPL（代码 + 中文技术文档，非重叠 24 窗 × 2048）
- 本模型最终目录实测：**{ood_ppl:.4f}**（精确 `{ood_ppl:.12f}`）
- 参考：上一版交付 3.5543，分量 `W4A` 3.5416，分量 `W2B` 3.5653，分量 `C3` 3.5845。该诊断集仅作参考，未参与任何训练或码本优化。

### 推理速度与体积（vLLM 0.27.1 + `gptvq-vllm` 插件，TRITON_ATTN，开启 CUDA Graph）
下表为本交付目录与 B0 在**同一台机器同一张物理 GPU（1 号卡）背靠背实测**（先测本模型、后测 B0）：

| 输入长度 | 并发 | TPOT B0 (ms) | TPOT 本模型 (ms) | TPOT 差异 | TTFT B0 (ms) | TTFT 本模型 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
{speed_table}

- 1k 输入单并发 TPOT：本模型 **{our_c1:.3f} ms** vs B0 **{b0_c1:.3f} ms**（{(our_c1 - b0_c1) / b0_c1 * 100:+.2f}%），处于同一速度档。
- 磁盘体积：`model.safetensors` = **{size_bytes:,} 字节**（与 GPTVQ-w3 / B0 / 上一版分毫不差），Linear 平均位宽约 **3.508 bit/w**。
- `embed_tokens.weight` 与 `lm_head.weight` 已用 `safetensors.safe_open` 核验均为 **BF16** `[248320, 5120]`。
- `model.safetensors` SHA-256：`{sha256}`（同目录 `SHA256SUMS.txt`）。

## 命名与耗时说明
- 名字含义：`GPTVQ-w3` = 3bit GPTVQ v2 部署格式；`LayerMixPTQ-M09` = 第 09 号逐层/模块纯 PTQ 混合方案；`fastGEMV` = 使用 GPTVQ `fastGEMV` 推理内核；`20261229-1245` = 本交付目录组装日期时间；`asm12s` = 从已量化好的三个纯 PTQ 分量按规则组装导出的耗时（约 12 秒）。
- 若已有三个分量产物：组装仅 **约 12 秒**（本交付即如此得到）。
- 若从零重跑三个全量 64 层分量（单卡 RTX 5090 实测）：
  - 单卡串行：`W4A`（16,686s）+ `W3F`（16,511s）+ `C3`（17,825s）+ 组装（约 12s）≈ **51,034 秒（约 14.18 小时）**。
  - 三张卡并行：墙钟时间约等于最慢分量 `C3` ≈ **4.95 小时**（合计约 14.17 GPU·小时）。
  - 注：本混合方案每个模块只取一个分量，理论上也可只量化用到的层子集（如 `W3F` 只算注意力层、`C3` 只算 16~31 层），可进一步省去未采用模块的量化时间；本次为直接复用已跑完的整网分量。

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
  --served-model-name qwen38-layermixptq-m09-w3 \\
  --quantization gptvq --dtype bfloat16 \\
  --attention-backend TRITON_ATTN \\
  --max-model-len 12288 --max-num-batched-tokens 8192 --max-num-seqs 16 \\
  --gpu-memory-utilization 0.90 \\
  --tool-call-parser qwen3_xml --enable-auto-tool-choice \\
  --limit-mm-per-prompt '{{"image":0,"video":0}}'
```

## 复现文件位置
- 组装脚本：`{ROOT / 'scripts/build_hybrid_v2.py'}`，组装配置：`{ROOT / 'results/hyb_M09_assign.json'}`
- 精确 Gauss-Seidel 索引优化：`{ROOT / 'mix_quant/index_opt_gs.py'}`；Jacobi 索引优化：`{ROOT / 'mix_quant/index_opt.py'}`
- `W4A` 全量量化工作目录与配置：`{ROOT / 'full_ptq_wave4/W4A/work'}`
- `W3F` 全量量化工作目录与配置：`{ROOT / 'full_ptq_wave3/W3F_seq_base_gs10s16/work'}`
- `C3` 全量量化工作目录与配置：`{ROOT / 'full_ptq_runs/C3_s16_idx8d05/work'}`
- 最终目录 PPL/OOD 实测 JSON：`{ROOT / 'results/final_m09_ppl_ood.json'}`
- 最终目录背靠背速度 JSON：`{ROOT / 'results/speed_final_m09_gpu1.json'}`、`{ROOT / 'results/speed_B0_b2b_final_m09_gpu1.json'}`
- MMLU-Pro 原始结果 JSON：`{mmlu_path}`
"""
    (FINAL_DIR / "README.md").write_text(readme, encoding="utf-8")

    summary = {
        "model_dir": str(FINAL_DIR),
        "model_type": "GPTVQ v2 format 3-bit pure PTQ module/layer-wise hybrid (LayerMixPTQ-M09)",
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
        "mmlu_pro_result_json": str(mmlu_path),
        "composition_rule": {
            "default": "W4A",
            "all_layers_attention_linear_attn_self_attn": "W3F",
            "layers_16_31_all_linear_override": "C3",
        },
        "sources": {
            "W4A": {
                "work_dir": str(ROOT / "full_ptq_wave4/W4A/work"),
                "quant_seconds": 16686.2,
                "config": json.loads((ROOT / "full_ptq_wave4/W4A/work/run_config.json").read_text()),
            },
            "W3F": {
                "work_dir": str(ROOT / "full_ptq_wave3/W3F_seq_base_gs10s16/work"),
                "quant_seconds": 16511.1,
                "config": json.loads((ROOT / "full_ptq_wave3/W3F_seq_base_gs10s16/work/run_config.json").read_text()),
            },
            "C3": {
                "work_dir": str(ROOT / "full_ptq_runs/C3_s16_idx8d05/work"),
                "quant_seconds": 17824.5,
                "config": json.loads((ROOT / "full_ptq_runs/C3_s16_idx8d05/work/run_config.json").read_text()),
            },
        },
        "assembly_seconds_approx": 12,
        "source_hybrid_assign_json": str(ROOT / "results/hyb_M09_assign.json"),
        "speed_back_to_back_gpu1": {
            "ours_json": str(ROOT / "results/speed_final_m09_gpu1.json"),
            "b0_json": str(ROOT / "results/speed_B0_b2b_final_m09_gpu1.json"),
        },
    }
    (FINAL_DIR / "QUANTIZATION_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name in ("README.md", "QUANTIZATION_SUMMARY.json", "SHA256SUMS.txt"):
        os.chmod(FINAL_DIR / name, 0o644)
    os.chmod(FINAL_DIR, 0o755)
    print(f"Docs written to {FINAL_DIR}")


if __name__ == "__main__":
    main()
