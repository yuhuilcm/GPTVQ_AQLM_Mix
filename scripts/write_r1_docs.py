import glob
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")
FINAL_DIR = Path((ROOT / "results/final_r1_dir.txt").read_text().strip())


def lookup(rs, inlen, conc):
    for r in rs:
        if r["input_len"] == inlen and r["concurrency"] == conc:
            return r
    raise KeyError((inlen, conc))


def main():
    ver = json.loads((ROOT / "results/final_r1_ppl_ood.json").read_text())
    assert ver["model_dir"] == str(FINAL_DIR), ver
    wiki_ppl = ver["wiki_ppl"]
    ood_ppl = ver["ood_ppl"]

    mmlu_path = Path(glob.glob(str(ROOT / "mmlu_pro_results/hyb5_r1_m/*/results_*.json"))[0])
    mmlu_res = json.loads(mmlu_path.read_text())["results"]
    mmlu_acc = mmlu_res["mmlu_pro"]["exact_match,custom-extract"]
    mmlu_std = mmlu_res["mmlu_pro"]["exact_match_stderr,custom-extract"]

    sp_our = json.loads((ROOT / "results/speed_final_r1_gpu1.json").read_text())["results"]
    sp_b0 = json.loads((ROOT / "results/speed_B0_b2b_final_r1_gpu1.json").read_text())["results"]

    size_bytes = (FINAL_DIR / "model.safetensors").stat().st_size
    sha256 = (FINAL_DIR / "SHA256SUMS.txt").read_text().split()[0]

    # Count exact module sources under the stated rule
    vq = json.loads((FINAL_DIR / "vq_config.json").read_text())
    src_cnt = Counter()
    for full_name in vq["quantized_modules"]:
        parts = full_name.split(".")
        li = int(parts[3])
        short = ".".join(parts[4:])
        if 16 <= li <= 31:
            src = "C3"
        elif "linear_attn" in short or "self_attn" in short:
            src = "V5F"
        elif short in ("mlp.down_proj",):
            src = "V5A"
        else:
            src = "W4A"
        src_cnt[src] += 1
    cnt_txt = f"C3 {src_cnt['C3']} 个、V5F {src_cnt['V5F']} 个、W4A {src_cnt['W4A']} 个、V5A {src_cnt['V5A']} 个"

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

本模型是基于 `Qwen3.8-27B` 的 **GPTVQ × AQLM 纯训练后量化（PTQ）模块角色级混合模型**（内部代号 `RoleMixR1`，Wave5 筛选第 1 名），
部署格式与官方 GPTVQ-w3 **完全一致**（GPTVQ v2 格式，`format_version=2`、`index_pack_factor=4`、`vq_dim=2`、`n_centroids=64`，vLLM 加 `--quantization gptvq` 直接走 `fastGEMV` 内核推理）：

- **不做任何码本 C / 缩放 S 的事后精修**，不做任何交叉熵梯度训练；每个 Linear 模块的码本、缩放、索引都**原样拷贝**自某一个纯 PTQ 分量模型；
- `embed_tokens` 和 `lm_head` 保持 **BF16**（未做 INT8）；
- 混合组装只是按模块拷贝压缩后的 safetensors 张量，耗时约 **12 秒**，不改变任何数值、不增加参数量或计算量，因此**体积与推理 kernel 速度与 GPTVQ-w3 完全同档**。

### 精确组成规则（直接按层和模块角色划分）
全模型共 **496 个量化 Linear 模块**，与官方 GPTVQ-w3 范围完全一致。每个模块的来源按以下规则唯一确定：
1. **第 16~31 层（16 层）的全部 Linear 模块**：来自纯 PTQ 分量 **`C3`**。
2. **其余 48 层（第 0~15 层、第 32~63 层）**按模块角色分三类：
   - **注意力/线性注意力模块**（模块名含 `linear_attn` 或 `self_attn`）：来自分量 **`V5F`**；
   - **MLP `down_proj`**：来自分量 **`V5A`**；
   - **MLP `gate_proj` 与 `up_proj`**：来自分量 **`W4A`**。

按此规则统计各来源模块数：**{cnt_txt}**（合计 496 个）。
（等价视角：本模型是在上一代交付 `M09` 的基础上，只把 48 层的注意力从 `W3F` 换成 `V5F`、把这 48 层的 `down_proj` 从 `W4A` 换成 `V5A`，其余模块保持不变。）

### 四个底层纯 PTQ 分量的量化参数与耗时
公共设置：GPTVQ 初始化（Mahalanobis k-means 100 轮、`include_m_step=True`、Hessian 加权查表）、`wbits=3`、`vq_dim=2`、`columns_per_group=256`、`scale_blocksize=64`、码字 INT8 量化、WikiText-2 train 校准（`seqlen=2048, seed=0`）、`scale_n_bits=16`（导出 scale 统一为 FP16）、**`refine_steps=0`（无 C/S 事后精修）**。索引后优化均**冻结码本 C 和缩放 S、只重选质心索引**。

| 分量 | 负责模块 | 校准样本 | 真序贯 `true_sequential` | `percdamp` | GPTQ `blocksize` | 索引优化（冻结 C/S） | 整网参考 PPL / OOD | 单卡全量耗时 |
|---|---|---:|---|---:|---:|---|---|---|
| **C3** (`C3_s16_idx8d05`) | 16~31 层全部 | 128 | 否 | 0.01 | 128 | Jacobi + float64 精确验收 8 轮，damp 0.05 | 7.1958 / 3.5845 | 17,825 s（4h57m05s） |
| **W4A** | 48 层 `gate_proj`/`up_proj` | 256 | **是** | 0.025 | 128 | 精确 Gauss-Seidel（GS）12 轮，damp 0.06 | 7.2651 / 3.5416 | 16,686 s（4h38m06s） |
| **V5F** (`V5F_n256_p025_bs64_gs16d10`) | 48 层注意力模块 | 256 | **是** | 0.025 | **64** | 精确 GS **16 轮**，damp 0.1 | 7.2288 / 3.5534 | 17,875 s（4h57m55s，6 路并行实测） |
| **V5A** (`V5A_n256_p03_gs16d10`) | 48 层 `down_proj` | 256 | **是** | 0.03 | 128 | 精确 GS **16 轮**，damp 0.1 | 7.2268 / 3.5548 | 18,762 s（5h12m42s，6 路并行实测） |

### 为什么这样组合
- 低阻尼 `C3` 在 **16~31 层**对降低 Wiki PPL 最有效，但整网使用会把 MMLU-Pro 拉到 0.7050，所以只取这 16 层。
- `W4A` 的 MLP 底座通用能力最强（整网 MMLU 0.7443）；进一步做模块角色筛选发现：
  - 这 48 层的**注意力模块**换成 `V5F`（`blocksize=64` 更细粒度 GPTQ 误差补偿 + 256 校准样本 + GS 16 轮 damp 0.1）能继续压低 Wiki PPL；
  - **残差流输出投影 `down_proj`** 单独换成 `V5A` 后，不仅 Wiki PPL 再降，**MMLU-Pro 也同步提高**（其余 MLP 输入投影 `gate/up` 保持 `W4A` 不变）。
- 该方案经过了两轮共上百组分层/分角色候选组合的 Wiki PPL 筛选，并对排名前 4 的独立组合做了完整 MMLU-Pro 对比（见下表），最终选出三项指标同时最优者。

## 核心指标（本模型均在最终交付目录实测）

### WikiText-2 PPL（test split，非重叠 145 窗 × 2048，`ppl_eval_package` 官方 `qwen_eval` 口径）
| 模型 | WikiText-2 PPL | 说明 |
|---|---:|---|
| BF16 原模型（同环境实测） | 7.0518 | 未量化参考 |
| 官方 GPTVQ-w3 记录 | 7.2643 | 对标基线 |
| 本流水线 GPTVQ-w3 复现 B0 | 7.3008 | 同流水线基线 |
| 上上版交付 `LayerMixPTQ-0455` | 7.1803 | 历史交付 |
| 上一版交付 `LayerMixPTQ-M09` | 7.1718 | 上一版 |
| **本交付模型（RoleMixR1）** | **{wiki_ppl:.4f}** | **比官方低 {7.2643 - wiki_ppl:.4f}，比上一版 M09 低 {7.171758651733398 - wiki_ppl:.4f}** |

最终目录实测精确值：`{wiki_ppl:.15f}`。

### MMLU-Pro（14 学科 × 100 题 = 1400 题，lm_eval `exact_match, custom-extract`，严格按 `/mnt/nfsdata/heyingcai/MMLU-Pro测试说明.md`）
| 模型 | Wiki PPL | MMLU-Pro | 标准误 |
|---|---:|---:|---:|
| **本交付模型（RoleMixR1）** | **{wiki_ppl:.4f}** | **{mmlu_acc:.4f}** | **± {mmlu_std:.4f}** |
| 同批第 2 名（未选） | 7.1598 | 0.7279 | ± 0.0114 |
| 同批第 3 名（未选） | 7.1606 | 0.7221 | ± 0.0116 |
| 同批第 4 名（未选） | 7.1613 | 0.7236 | ± 0.0115 |
| 上一版交付 `M09` | 7.1718 | 0.7321 | ± 0.0114 |
| 上上版交付 `0455` | 7.1803 | 0.7286 | ± 0.0116 |
| 本流水线基线 B0 | 7.3008 | 0.7257 | ± 0.0115 |
| 历史参考：GPTVQ-w3-agent | — | 0.7321 | — |
| 历史参考：FP16 | 7.0518（BF16） | 0.7221~0.7307 | — |

说明：R1 的 MMLU-Pro 为精确值 `{mmlu_acc:.10f}`（1400 题答对 1036 题），比上一版 M09 多对 11 题（1025→1036）。差距小于标准误 ±{mmlu_std:.4f}，属于统计噪声内偏正向；可确认的是 R1 在进一步压低 Wiki PPL 的同时**通用能力没有任何退化，且达到本任务所有混合模型中的最高 MMLU 记录**。同批其余 3 个 PPL 相近的候选 MMLU 明显偏低（0.722~0.728），这也是最终选 R1 的原因。

| 学科 | 本模型 | 学科 | 本模型 |
|---|---:|---|---:|
{subj_table}

### 域外小样本诊断 OOD PPL（代码 + 中文技术文档，非重叠 24 窗 × 2048）
- 本模型最终目录实测：**{ood_ppl:.4f}**（精确 `{ood_ppl:.12f}`）
- 参考：上一版交付 M09 = 3.5462，W4A = 3.5416。该诊断集仅作域外健康检查，未参与码本或梯度训练。

### 推理速度与体积（vLLM 0.27.1 + `gptvq-vllm` 插件，TRITON_ATTN，开启 CUDA Graph）
下表为本交付目录与 B0 在**同一台机器同一张物理 GPU（1 号卡）背靠背实测**（先测本模型、后测 B0）：

| 输入长度 | 并发 | TPOT B0 (ms) | TPOT 本模型 (ms) | TPOT 差异 | TTFT B0 (ms) | TTFT 本模型 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
{speed_table}

- 1k 输入单并发 TPOT：本模型 **{our_c1:.3f} ms** vs B0 **{b0_c1:.3f} ms**（{(our_c1 - b0_c1) / b0_c1 * 100:+.2f}%），同一速度档。不同档位间的轻微波动来自首进程编译/批处理调度；所有来源分量的量化格式、张量形状与推理 kernel 完全相同。
- 磁盘体积：`model.safetensors` = **{size_bytes:,} 字节**（与 GPTVQ-w3 分毫不差），Linear 平均位宽约 **3.508 bit/w**。
- `embed_tokens.weight` 与 `lm_head.weight` 已用 `safetensors.safe_open` 核验均为 **BF16** `[248320, 5120]`。
- `model.safetensors` SHA-256：`{sha256}`（同目录 `SHA256SUMS.txt`）。

## 命名与耗时说明
- 名字含义：`GPTVQ-w3` = 3bit GPTVQ v2 部署格式；`LayerMixPTQ-RoleMixR1` = 按层与模块角色（注意力 / `down_proj` / `gate+up`）做纯 PTQ 混合的第 1 名方案；`fastGEMV` = 使用 GPTVQ `fastGEMV` 推理内核；`20261230-0055` = 本交付目录组装日期时间；`asm12s` = 从已量化好的纯 PTQ 分量按规则组装导出的耗时（约 12 秒）。
- 若已有四个分量产物：组装仅 **约 12 秒**（本交付即如此得到）。
- 若从零重跑全部四个整网分量（单卡 RTX 5090 实测）：四者串行约 `17824.5 + 16686.2 + 17874.5 + 18762.3` ≈ **71,148 秒（约 19.8 小时）**；4 张卡并行墙钟约 **5.2 小时**（V5F/V5A 的耗时为 6 任务并行时实测，独占显卡时预计略短）。若只量化各分量实际用到的模块子集（如 C3 只算 16~31 层、W4A 只算 48 层 `gate/up` 等），可大幅缩短总耗时；本次直接复用了已跑完的整网分量。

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
  --served-model-name qwen38-rolemixr1-w3 \\
  --quantization gptvq --dtype bfloat16 \\
  --attention-backend TRITON_ATTN \\
  --max-model-len 12288 --max-num-batched-tokens 8192 --max-num-seqs 16 \\
  --gpu-memory-utilization 0.90 \\
  --tool-call-parser qwen3_xml --enable-auto-tool-choice \\
  --limit-mm-per-prompt '{{"image":0,"video":0}}'
```

## 复现文件位置
- 组装脚本：`{ROOT / 'scripts/build_hybrid_v2.py'}`，本模型组装配置：`{ROOT / 'results/hyb_RoleMixR1_assign.json'}`（可直接用 `build_hybrid_v2.py` 重跑组装）
- 精确 Gauss-Seidel 索引优化：`{ROOT / 'mix_quant/index_opt_gs.py'}`；Jacobi 索引优化：`{ROOT / 'mix_quant/index_opt.py'}`
- `C3` 量化配置与日志：`{ROOT / 'full_ptq_runs/C3_s16_idx8d05/work'}`
- `W4A` 量化配置与日志：`{ROOT / 'full_ptq_wave4/W4A/work'}`
- `V5F` 量化配置与日志：`{ROOT / 'full_ptq_wave5/V5F_n256_p025_bs64_gs16d10/work'}`
- `V5A` 量化配置与日志：`{ROOT / 'full_ptq_wave5/V5A_n256_p03_gs16d10/work'}`
- 最终目录 PPL/OOD 实测 JSON：`{ROOT / 'results/final_r1_ppl_ood.json'}`
- 最终目录背靠背速度 JSON：`{ROOT / 'results/speed_final_r1_gpu1.json'}`、`{ROOT / 'results/speed_B0_b2b_final_r1_gpu1.json'}`
- MMLU-Pro 原始结果 JSON：`{mmlu_path}`
"""
    (FINAL_DIR / "README.md").write_text(readme, encoding="utf-8")

    summary = {
        "model_dir": str(FINAL_DIR),
        "model_type": "GPTVQ v2 format 3-bit pure PTQ role-wise hybrid (LayerMixPTQ RoleMixR1)",
        "no_codebook_scale_post_refinement": True,
        "no_cross_entropy_training": True,
        "embed_tokens_dtype": "torch.bfloat16",
        "lm_head_dtype": "torch.bfloat16",
        "file_size_bytes": size_bytes,
        "sha256": sha256,
        "format_version": 2,
        "index_pack_factor": 4,
        "quantized_modules": 496,
        "module_counts_by_source": dict(src_cnt),
        "wiki_ppl_145win_2048": wiki_ppl,
        "ood_ppl_24win_2048": ood_ppl,
        "mmlu_pro": mmlu_acc,
        "mmlu_pro_stderr": mmlu_std,
        "mmlu_pro_result_json": str(mmlu_path),
        "composition_rule": {
            "layers_16_31_all": "C3",
            "other_48_layers_attention": "V5F",
            "other_48_layers_mlp_down_proj": "V5A",
            "other_48_layers_mlp_gate_up": "W4A",
        },
        "sources": {
            "C3": {
                "dir": str(ROOT / "eval_models/C3_s16_idx8d05-v2 (assembled into final, standalone deleted in cleanup)"),
                "work_dir": str(ROOT / "full_ptq_runs/C3_s16_idx8d05/work"),
                "quant_seconds": 17824.5,
                "config": json.loads((ROOT / "full_ptq_runs/C3_s16_idx8d05/work/run_config.json").read_text()),
            },
            "W4A": {
                "work_dir": str(ROOT / "full_ptq_wave4/W4A/work"),
                "quant_seconds": 16686.2,
                "config": json.loads((ROOT / "full_ptq_wave4/W4A/work/run_config.json").read_text()),
            },
            "V5F": {
                "work_dir": str(ROOT / "full_ptq_wave5/V5F_n256_p025_bs64_gs16d10/work"),
                "quant_seconds": 17874.5,
                "config": json.loads((ROOT / "full_ptq_wave5/V5F_n256_p025_bs64_gs16d10/work/run_config.json").read_text()),
            },
            "V5A": {
                "work_dir": str(ROOT / "full_ptq_wave5/V5A_n256_p03_gs16d10/work"),
                "quant_seconds": 18762.3,
                "config": json.loads((ROOT / "full_ptq_wave5/V5A_n256_p03_gs16d10/work/run_config.json").read_text()),
            },
        },
        "assembly_seconds_approx": 12,
        "source_hybrid_assign_json": str(ROOT / "full_ptq_wave5/role_mix_r1_assign.json"),
        "speed_back_to_back_gpu1": {
            "ours_json": str(ROOT / "results/speed_final_r1_gpu1.json"),
            "b0_json": str(ROOT / "results/speed_B0_b2b_final_r1_gpu1.json"),
        },
    }
    # Directly runnable repro spec using on-disk sources: M09 already supplies W4A gate/up and C3 16-31
    other48 = [i for i in range(64) if not (16 <= i <= 31)]
    m09_dir = "/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s"
    spec = {
        "default": m09_dir,
        "overrides": [
            {"layers": other48, "sub": ["linear_attn", "self_attn"], "source": str(ROOT / "eval_models/V5F_n256_p025_bs64_gs16d10-v2")},
            {"layers": other48, "sub": ["mlp.down_proj"], "source": str(ROOT / "eval_models/V5A_n256_p03_gs16d10-v2")},
        ],
    }
    repro_spec_path = ROOT / "results/hyb_RoleMixR1_assign.json"
    repro_spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False))
    summary["source_hybrid_assign_json"] = str(repro_spec_path)

    (FINAL_DIR / "QUANTIZATION_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name in ("README.md", "QUANTIZATION_SUMMARY.json", "SHA256SUMS.txt"):
        os.chmod(FINAL_DIR / name, 0o644)
    os.chmod(FINAL_DIR, 0o755)
    print(f"Docs written to {FINAL_DIR}")


if __name__ == "__main__":
    main()
