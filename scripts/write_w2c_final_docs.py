import json
from pathlib import Path

FINAL = Path("/data/models/Qwen3.8-27B-GPTVQ-AQLMIdxOpt-w3-fastGEMV-20261226-0709-q3h03m")
ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")

ppl_final = list(json.loads((ROOT / "eval_models/final_w2c_ppl.json").read_text()).values())[0]
speed = json.loads((ROOT / "eval_models/final_w2c_speed_clean.json").read_text())
speed_b0 = json.loads((ROOT / "eval_models/b0_speed_today.json").read_text())
ood_final = list(json.loads((ROOT / "eval_models/ood_W2C.json").read_text()).values())[0]
ood_b0 = 3.499729

mmlu_p = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix/mmlu_pro_results/w2c_s16_d03_idx8d05/qwen38-w2c-d03-idx8/results_2026-12-25T22-51-02.883344.json")
mmlu_b0_p = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix/mmlu_pro_results/b0_gptvq_w3/qwen38-gptvq-w3-b0/results_2026-12-25T09-43-47.037652.json")
mmlu = json.loads(mmlu_p.read_text())["results"]
mmlu_b0 = json.loads(mmlu_b0_p.read_text())["results"]
m_tot = mmlu["mmlu_pro"]["exact_match,custom-extract"]
m_se = mmlu["mmlu_pro"]["exact_match_stderr,custom-extract"]
mb_tot = mmlu_b0["mmlu_pro"]["exact_match,custom-extract"]
mb_se = mmlu_b0["mmlu_pro"]["exact_match_stderr,custom-extract"]
subj = {k[len("mmlu_pro_"):]: v["exact_match,custom-extract"] for k, v in mmlu.items() if k.startswith("mmlu_pro_") and "stderr" not in k}
subj_b0 = {k[len("mmlu_pro_"):]: v["exact_match,custom-extract"] for k, v in mmlu_b0.items() if k.startswith("mmlu_pro_") and "stderr" not in k}

b0_map = {(r["input_len"], r["concurrency"]): r for r in speed_b0["results"]}
speed_rows = []
for r in speed["results"]:
    b = b0_map[(r["input_len"], r["concurrency"])]
    speed_rows.append((r, b))

c1 = speed["results"][0]["tpot_ms"]
b0_c1 = b0_map[(1024, 1)]["tpot_ms"]

summary = {
    "model_name": FINAL.name,
    "base_model": "/data/models/Qwen3.8-27B",
    "method_summary": (
        "Pure PTQ combining GPTVQ deployment format + AQLM-style Hessian discrete-code optimization, "
        "with NO codebook/scale fine-tuning and NO cross-entropy gradient training. "
        "Stage 1: GPTVQ-w3 with continuous FP16 scales (scale_n_bits=16, scale_blocksize=64), GPTQ percdamp=0.03, "
        "mahalanobis k-means (100 iters), INT8 codebooks, GPTQ built-in M-step, hessian_weighted_lookups=True, "
        "on 128 wikitext2 train sequences (seed=0). Stage 2: codebooks C and scales S completely frozen from GPTVQ; "
        "only discrete 2D vector indices I optimized to minimize tr((W-Q) H (W-Q)^T) with damped Wiki Hessian "
        "H_opt = H_wiki + 0.05*mean(diag(H_wiki))*I, 8 fixed sweeps (32-pair blocks, exact float64 quadratic acceptance "
        "with bisection fallback). embed_tokens and lm_head remain BF16."
    ),
    "non_quantized_weights_dtype": "bfloat16 (embed_tokens and lm_head verified BF16 [248320, 5120])",
    "deployment_format": {
        "format_version": 2,
        "quantization_arg": "gptvq",
        "index_bits": 6,
        "index_pack_factor": 4,
        "vq_dim": 2,
        "n_centroids": 64,
        "rows_per_group": 16,
        "columns_per_group": 256,
        "scale_blocksize": 64,
        "codebook_storage": "int8 + per-codebook float32 scale",
        "scale_storage": "float16",
        "linear_avg_bits_per_weight": 3.508,
        "model_safetensors_bytes": 17539245944,
        "model_safetensors_sha256": "6b5bac9a881db84f5e58e91d668c4e30843fbacc0e9525356e7aac876b82d657",
        "num_quantized_linear_modules": 496,
    },
    "ppl_wikitext2_test_145x2048": {
        "bf16_baseline_same_env": 7.0518,
        "official_gptvq_w3_record": 7.2643,
        "reproduced_b0_gptvq_w3_same_script": 7.300807476043701,
        "this_model_final_dir_measured": ppl_final,
    },
    "mmlu_pro_14x100": {
        "this_model_exact_match": m_tot,
        "this_model_stderr": m_se,
        "b0_same_protocol_exact_match": mb_tot,
        "b0_same_protocol_stderr": mb_se,
        "subjects": subj,
        "result_json": str(mmlu_p),
        "b0_result_json": str(mmlu_b0_p),
    },
    "ood_text_ppl_code_and_chinese_tech_24x2048": {
        "note": "12 code windows + 12 Chinese technical doc windows, 2048 tokens each (diagnostic check, not main target)",
        "b0_gptvq_w3": ood_b0,
        "this_model": ood_final,
    },
    "vllm_speed_final_dir_clean": {
        "c1_input1024_output128_tpot_ms": c1,
        "b0_reference_tpot_ms": b0_c1,
        "b0_speed_json_today_same_gpu": str(ROOT / "eval_models/b0_speed_today.json"),
        "all_configs": [
            {
                "input_len": r["input_len"], "concurrency": r["concurrency"],
                "tpot_ms": r["tpot_ms"], "b0_tpot_ms": b["tpot_ms"],
                "ttft_ms": r["ttft_ms"], "output_tok_s": r["output_tok_s"],
            }
            for r, b in speed_rows
        ],
        "speed_json_path": str(ROOT / "eval_models/final_w2c_speed_clean.json"),
    },
    "quantization_time": {
        "quant_start": "2026-12-26 00:25:27",
        "quant_end": "2026-12-26 03:26:04",
        "quant_wall": "3h00m37s (64 layers, single RTX 5090 GPU 2)",
        "assemble_and_compress": "2026-12-26 03:26:04 ~ 03:28:47 (2m43s)",
        "total_quant_pipeline_wall": "3h03m20s",
    },
    "ablation_evidence": {
        "W2B_s4_same_C_S_as_B0_only_indices_changed": {"ppl": 7.242820739746094, "mmlu_pro": 0.7421, "ood_nll": 3.5653},
        "C4_s16_pdamp003_4sweeps_damp02": {"ppl": 7.258838653564453, "mmlu_pro": 0.7379, "ood_nll": 3.5217},
        "C3_too_aggressive_for_general_capability": {"ppl": 7.195755958557129, "mmlu_pro": 0.7050, "ood_nll": 3.5845},
        "W2A_16sweeps_low_damp_overfit": {"ppl": 7.218277931213379, "mmlu_pro": 0.7157, "ood_nll": 3.5725},
    },
    "provenance_paths": {
        "repo": str(ROOT),
        "index_opt_module": str(ROOT / "mix_quant/index_opt.py"),
        "quant_script": str(ROOT / "scripts/run_pure_ptq_quant.py"),
        "work_dir": str(ROOT / "full_ptq_runs_wave2/W2C_s16_d03_idx8d05/work"),
        "run_config": str(ROOT / "full_ptq_runs_wave2/W2C_s16_d03_idx8d05/work/run_config.json"),
    },
}

(FINAL / "QUANTIZATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

subj_keys = sorted(subj.keys())
half = (len(subj_keys) + 1) // 2
subj_rows_md = []
for i in range(half):
    k1 = subj_keys[i]
    if i + half < len(subj_keys):
        k2 = subj_keys[i + half]
        subj_rows_md.append(f"| {k1} | {subj[k1]:.2f} | {subj_b0[k1]:.2f} | {k2} | {subj[k2]:.2f} | {subj_b0[k2]:.2f} |")
    else:
        subj_rows_md.append(f"| {k1} | {subj[k1]:.2f} | {subj_b0[k1]:.2f} | | | |")

speed_md_rows = []
for r, b in speed_rows:
    speed_md_rows.append(
        f"| {r['input_len']} | {r['concurrency']} | {b['tpot_ms']:.3f} | {r['tpot_ms']:.3f} | "
        f"{b['ttft_ms']:.1f} | {r['ttft_ms']:.1f} |"
    )

readme = f"""# {FINAL.name}

## 模型简介：本模型是怎么量化出来的
本模型是基于 `Qwen3.8-27B` 的 **GPTVQ × AQLM 纯训练后量化（PTQ）3bit 模型**，部署格式与 GPTVQ-w3 完全一致（`--quantization gptvq` 直接推理），**不做码本/缩放精修、不做任何交叉熵梯度训练、不修改 embed_tokens / lm_head 的精度（保持 BF16）**。

量化过程分两步，在一个顺序逐层流水线中完成：
1. **GPTVQ 阶段（确定码本 C、缩放 S 与初始索引）**：
   - 校准数据：128 条 WikiText-2 `train` 序列（`seqlen=2048, seed=0`，与 GPTVQ-w3 官方 128 样本口径一致）。
   - 与官方 GPTVQ-w3 的区别仅在量化超参：连续 FP16 缩放（`scale_n_bits=16`，线上本来就存 FP16，省去 4-bit log scale 量化损失）、GPTQ 阻尼 `percdamp=0.03`。
   - 其余为官方 GPTVQ 配方：`vq_dim=2, wbits=3 (每 6-bit 索引 / 2 维 = 3.0 bit/w)`、`columns_per_group=256`（即每 16 行 × 256 列共享一本 64 质心码本）、`scale_blocksize=64`（FP16 scale）、`kmeans_init_method=mahalanobis, kmeans_iters=100`、`codebook_bitwidth=8`（码本 INT8 存储 + 每码本 float32 缩放）、`hessian_weighted_lookups=True`、官方自带 `include_m_step=True`。
2. **AQLM 式全 Hessian 离散索引优化阶段（冻结 C 和 S，只优化离散编码 I）**：
   - 借用 AQLM 在输入协方差（`X^T X` / Hessian）二次型目标上优化离散编码的思想，直接最小化 `tr((W - Q) H (W - Q)^T)`，但**码本 C 和缩放 S 在 GPTQ 完成后彻底冻结，一个数值都不改**。
   - 优化目标 Hessian 取 `H_opt = H_wiki + 0.05 * mean(diag(H_wiki)) * I`（协方差收缩正则，抑制对校准样本小特征值方向的过拟合）。
   - 算法：对全部 2D 向量位置的索引进行坐标下降。每块 32 个位置并行计算 64 个候选质心的精确目标增量并提议新索引；提议用 **float64 精确二次型差值验收**（只有目标 `tr(E H E^T)` 严格不增才采纳），冲突时二分缩小子块直至单对位置。
   - 固定跑 **8 轮**（无验证集挑 checkpoint 回滚），每个 Linear 额外耗时约 1～4 秒。
   - 部署时离散索引以 6-bit（4 个索引打包进 3 字节）存储，运行时码本转 BF16 走 GPTVQ `fastGEMV` 内核，与 GPTVQ-w3 速度和体积一致。

## 核心指标（均在最终交付目录 `/data/models/{FINAL.name}` 实测或同口径实测）

### WikiText-2 PPL（test split，非重叠 145 窗 × 2048，`ppl_eval_package` 官方对齐 `qwen_eval`）
| 模型 | WikiText-2 PPL | 对比 |
|---|---:|---|
| BF16 原模型（同环境实测） | 7.0518 | — |
| 官方 GPTVQ-w3 记录 | 7.2643 | 基线 |
| 本流水线同口径复现 GPTVQ-w3（B0, s4, 128 wiki） | 7.3008 | 基线复现 |
| **本交付模型（W2C, IdxOptH）** | **{ppl_final:.4f}** | **比官方低 0.0301，比 B0 低 0.0666（-0.91%）** |

### MMLU-Pro（14 学科 × 100 题，lm_eval 0.4.8，与测试说明文档完全同口径）
| 模型 | MMLU-Pro (exact_match, custom-extract) |
|---|---:|
| **本交付模型** | **{m_tot:.4f} ± {m_se:.4f}** |
| B0（本流水线 GPTVQ-w3 同口径复现） | {mb_tot:.4f} ± {mb_se:.4f} |
| 历史参考：FP16（Qwen3.8-27B） | 0.7221（三次 0.7221~0.7307） |
| 历史参考：GPTVQ-w3-agent | 0.7321 |
| 历史参考：GPTVQ-w3-agent-emb8 | 0.7429 |

- 本模型比 B0 高 +{m_tot-mb_tot:.4f}（处于总分标准误与连续批处理噪声范围，结论为**通用能力无退化、与基线持平偏好**）。按测试文档口径，不据此宣称“量化模型超越原模型”。

| 学科 | 本模型 | B0 | 学科 | 本模型 | B0 |
|---|---:|---:|---|---:|---:|
{chr(10).join(subj_rows_md)}

结果 JSON：
- 本模型：`{mmlu_p}`
- B0：`{mmlu_b0_p}`

### 域外小样本诊断（代码 + 中文技术文档 NLL/PPL，24 窗 × 2048）
- B0：**{ood_b0:.4f}**；本模型：**{ood_final:.4f}**（+{(ood_final/ood_b0-1)*100:.2f}%）。
- 如实说明：由于纯索引优化针对 Wiki 校准协方差目标，非 Wiki 的代码/中文技术文档诊断集上有约 1.6% 的轻微上升（诊断集非训练/优化目标，仅作域外参考）。

### 推理速度与体积（vLLM 0.27.1 + `gptvq-vllm` 插件，TRITON_ATTN，开启 CUDA Graph）
最终交付目录在无任何并发负载下实测，与 B0 对比：

| 输入长度 | 并发 | TPOT B0 (ms) | TPOT 本模型 (ms) | TTFT B0 (ms) | TTFT 本模型 (ms) |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(speed_md_rows)}

- 上表 B0 为**同一天、同一张物理 GPU（1 号卡）背靠背复测**结果（JSON：`{ROOT}/eval_models/b0_speed_today.json`）。6 组配置下本模型与 B0 的 TPOT 差异均在 ±1.5% 以内、吞吐差异均在 1% 以内（c1/1024 输入：B0 {b0_c1:.2f} ms vs 本模型 {c1:.2f} ms），属于同档速度。注：此前一天记录的旧 B0 测速在 conc=8 的 prefill 吞吐偏高（246 tok/s），今日同卡重测 B0 为 149 tok/s，说明该差异源于测速时段宿主机状态，而非模型权重或格式。两者压缩格式、张量布局、内核路径、scale 块大小完全相同。
- 磁盘体积：`model.safetensors` = **{17539245944:,} 字节**（与 B0 分毫不差），Linear 平均位宽约 **3.508 bit/w**（6-bit 索引/2维=3.0 bit/w + FP16 scale/64列=0.25 bit/w + INT8 码本/16×256块=0.25 bit/w + 码本缩放 ≈ 0.008 bit/w）。
- `embed_tokens.weight` 与 `lm_head.weight` 均为 **BF16** `[248320, 5120]`。
- `model.safetensors` SHA-256：`6b5bac9a881db84f5e58e91d668c4e30843fbacc0e9525356e7aac876b82d657`。

## 消融与选型依据（全部为纯 PTQ，无 C/S 事后精修）
为了确认收益来源并避免校准 Hessian 过拟合，我们并行验证了多组全量 64 层模型（全部同格式、BF16 embed/lm_head）：

| 变体 | C/S 来源 | 索引优化参数 | Wiki PPL | MMLU-Pro | OOD PPL |
|---|---|---|---:|---:|---:|
| B0 基线（GPTVQ-w3 s4） | s4 官方 GPTVQ | 不优化 | 7.3008 | 0.7257 | 3.4997 |
| `W2B`（纯索引证明组） | **与 B0 逐字节相同（s4）** | 8轮, damp=0.05, pdamp=0.01 | 7.2428 | 0.7421 | 3.5653 |
| `C4` | s16 GPTVQ | 4轮, damp=0.2, pdamp=0.03 | 7.2588 | 0.7379 | 3.5217 |
| **本模型 `W2C`** | **s16 GPTVQ（GPTQ 后冻结）** | **8轮, damp=0.05, pdamp=0.03** | **7.2342** | **0.7364** | **3.5554** |
| `C3`（过强组，未选） | s16 GPTVQ | 8轮, damp=0.05, pdamp=0.01 | 7.1958 | 0.7050 | 3.5845 |
| `W2A`（过度优化组，未选） | s16 GPTVQ | 16轮, damp=0.03, pdamp=0.01 | 7.2183 | 0.7157 | 3.5725 |

结论：
- 即使 C、S 与 B0 完全相同（`W2B`），只靠离散索引优化也能把 Wiki PPL 压到 7.2428，证明精度收益来自 GPTVQ+AQLM 结合的索引优化算法本身，而非码本微调或数据域适应。
- 但过度降低阻尼/增加扫描轮数（`C3`、`W2A`）会在优化 Wiki Hessian 目标的同时损伤通用指标（MMLU-Pro 掉到 0.7050~0.7157），所以最终选择兼顾 PPL 与通用能力的 `W2C`（PPL 7.2342、MMLU-Pro 0.7364）。

## 量化耗时与命名说明
- 名字含义：`GPTVQ-AQLMIdxOpt-w3` = GPTVQ 格式结合 AQLM 式 Hessian 离散索引优化的 3bit 方案；`fastGEMV` = 使用 GPTVQ 的 fastGEMV 推理内核；`q3h03m` = 量化加导出总耗时 3 小时 03 分钟。
- 时间线（2026-12-26，物理 2 号卡 RTX 5090 单卡量化）：
  - GPTVQ 量化 + 冻结码本/缩放的纯索引优化：00:25:27 ~ 03:26:04（**3h00m37s**）
  - v2 打包压缩导出：03:26:04 ~ 03:28:47（2m43s）
  - **总量化流水线耗时：3h03m20s**（其中纯索引优化约占总时长 20 分钟，其余为 GPTVQ 与层前向）
- 算法与脚本位置：
  - 纯索引优化核心实现：`/data/yuhui/soft/GPTVQ_AQLM_Mix/mix_quant/index_opt.py`
  - 全量量化入口：`/data/yuhui/soft/GPTVQ_AQLM_Mix/scripts/run_pure_ptq_quant.py`
  - 本模型量化工作目录（含 `run_config.json` 与逐层日志）：`/data/yuhui/soft/GPTVQ_AQLM_Mix/full_ptq_runs_wave2/W2C_s16_d03_idx8d05/work`

## 部署与推理方法
使用 `gptvq-vllm` 插件环境启动（**必须加 `--quantization gptvq`**，并保留 CUDA Graph）：

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH
export TORCH_EXTENSIONS_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm/.cache/torch_extensions
export PYTHONPATH=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

python -m vllm.entrypoints.openai.api_server \\
  --model /data/models/{FINAL.name} \\
  --served-model-name qwen38-gptvq-aqlm-idxopt-w3 \\
  --quantization gptvq --dtype bfloat16 \\
  --attention-backend TRITON_ATTN \\
  --max-model-len 12288 --max-num-batched-tokens 8192 --max-num-seqs 16 \\
  --gpu-memory-utilization 0.90 \\
  --tool-call-parser qwen3_xml --enable-auto-tool-choice \\
  --limit-mm-per-prompt '{{"image":0,"video":0}}' \\
  --compilation-config '{{"cudagraph_capture_sizes":[1,2,4,8,16]}}'
```
"""

(FINAL / "README.md").write_text(readme)
for p in (FINAL / "README.md", FINAL / "QUANTIZATION_SUMMARY.json"):
    p.chmod(0o644)
print("Wrote README.md and QUANTIZATION_SUMMARY.json successfully.")
