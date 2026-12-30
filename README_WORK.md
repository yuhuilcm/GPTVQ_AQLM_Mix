# GPTVQ × AQLM 量化工作区说明（R1 完全复刻与接手手册）

> **本文档是当前工作区的权威接手文档，最后更新：2026-12-30。**
> 适用对象：下一次接手本任务的 AI 编程助手（机器人）或工程师。
> 目标：仅凭本文档即可完成两件事——
> 1. 在 `Qwen3.8-27B` 上**复刻当前交付的 RoleMixR1（R1）模型**（包含 12 秒字节级复刻路径和从零全量重量化路径）；
> 2. 把 **R1 的量化方法迁移到其他模型**（明确知道改哪些脚本、筛哪些层区间、按什么口径验收）。
>
> 早期 2026-12-24 的小规模模块验证记录已被本文替代；历史报告仍在 `results/VALIDATION_REPORT.md` 仅作存档参考。早期 `README_WORK.md` 中“冻结索引精修 C/S”“不使用 5/6 号卡、使用 7 号卡”等约定**均已作废**，以本文为准。

---

## 1. 必须遵守的用户硬约束（先读这一节再动手）

1. **GPU 纪律**：
   - **6 号、7 号卡绝对不碰**（有他人的 SGLang 服务常驻）。除非用户当次明确重新指定可用卡，默认只考虑 **0~5 号卡**，且启动前**必须执行 `nvidia-smi`** 查看实时占用（其他用户的 Ray 任务会间歇占用 0~5 号卡）。
   - **禁止使用 `pkill -f`**（容易误杀自己或他人的同名进程）。需要停自己启动的服务时，用脚本自带 PID / 进程组清理或精确 PID。
2. **算法约束**：
   - **禁止码本 C / 缩放 S 的事后精修**：所有分量 `refine_steps=0`、`reassign_rounds=0`；冻结索引只修 C/S 或解冻 C/S 优化都不允许。
   - **禁止交叉熵（CE）梯度训练**（不走 `run_e2e_ce_refine.py` / `block_refine.py` 等训练路线）。
   - 允许的纯 PTQ 机制：GPTVQ 原生初始化与量化（含其内部自带的 `include_m_step=True` 码本质心微调，这是 GPTVQ 算法内置步骤，不是事后精修），以及**冻结 C、S 只改离散索引 `I`** 的索引后优化（Gauss-Seidel 或 Jacobi）。
3. **格式与模块约束**：
   - 部署格式必须是 **GPTVQ v2**：`format_version=2`、`quant_method="gptvq"`、`index_bits=6`、`index_pack_factor=4`、`vq_dim=2`、`n_centroids=64`、`columns_per_group=256`、`scale_blocksize=64`、码字 INT8、scale 存 FP16（学习时 `scale_n_bits=16`）。
   - `embed_tokens` 与 `lm_head` **保持 BF16**（不量化、不做 INT8）。
   - vLLM 部署必须加 `--quantization gptvq`，走 `fastGEMV` 内核；`model.safetensors` 在 27B 上精确为 **17,539,245,944 字节**。
4. **测试约束**：
   - **不跑 `robot_lab`**（用户已明确不再测它）。
   - 主指标是 **WikiText-2 PPL**（官方 `ppl_eval_package` 的 `qwen_eval` 口径，非重叠 145 窗 × 2048）；辅助看 **OOD PPL**（24 窗代码 + 中文）与 **MMLU-Pro**（严格按 `/mnt/nfsdata/heyingcai/MMLU-Pro测试说明.md`：14 学科 × 100 = 1400 题，`--limit 100`，指标 `exact_match,custom-extract` 与 `exact_match_stderr,custom-extract`）。
5. **交付命名与目录内文档要求**：
   - 模型目录命名延续：`Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-<方案代号>-fastGEMV-YYYYMMDD-HHMM-asm<组装秒数>s`（或用户指定名字）。
   - 每个交付模型目录里除了权重和配置，必须包含：
     - `README.md`：写清“本模型是怎么量化出来的”（精确到层区间、模块角色、四个底层配方、超参、校准集、耗时），并附实测 PPL/MMLU/OOD/速度表（如实写劣势与统计噪声，不夸大）；
     - `QUANTIZATION_SUMMARY.json`：结构化记录配方来源、模块计数、超参和指标；
     - `SHA256SUMS.txt`：格式为 `sha256sum model.safetensors` 的标准输出（64 位哈希 + 两个空格 + `model.safetensors`）。

---

## 2. 核心交付物与验收基准数值

### 2.1 当前主交付：RoleMixR1（R1）

- 路径：`/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-RoleMixR1-fastGEMV-20261230-0055-asm12s`
- `model.safetensors`：
  - 字节数：`17539245944`（约 17.54 GB / 16.34 GiB；Linear 平均约 3.508 bit/w）
  - SHA-256：`05ce4748b8ac5562abe2e59f3bca4910d8e134e7c67421df5828881d79e2baee`
  - `embed_tokens.weight` 与 `lm_head.weight`：均为 BF16，形状 `[248320, 5120]`。
- 交付目录实测指标（最终目录直接测得）：
  - **WikiText-2 PPL = `7.1597900390625`（7.1598）**
  - **OOD PPL = `3.541271209716797`（3.5413）**
  - **MMLU-Pro = `0.74 ± 0.01137297`（0.7400 ± 0.0114，1400 题答对 1036 题）**
  - 速度：1 号卡与 B0 背靠背，输入 1024 / 并发 1，TPOT `10.539 ms`（同批 B0 `10.488 ms`，+0.48%，同一速度档）。

### 2.2 参照模型（均真实存在于磁盘）

| 名称 | 绝对路径 | Wiki PPL | MMLU-Pro | OOD PPL |
|---|---|---:|---:|---:|
| R1（当前交付） | `/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-RoleMixR1-fastGEMV-20261230-0055-asm12s` | 7.1598 | 0.7400 ± 0.0114 | 3.5413 |
| M09（上一版交付） | `/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s` | 7.1718 | 0.7321 ± 0.0114 | 3.5462 |
| 0455（上上版交付） | `/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-fastGEMV-20261229-0455-asm12s` | 7.1803 | 0.7286 ± 0.0116 | 3.5543 |
| B0（本流水线基线） | `/data/yuhui/soft/GPTVQ_AQLM_Mix/eval_models/Qwen3.8-27B-GPTVQ-w3-B0-s4-bf16emb` | 7.3008 | 0.7257 ± 0.0115 | 3.4997 |

其他参考：BF16 原模型（`/data/models/Qwen3.8-27B`）同环境 PPL 为 `7.0518`；官方 GPTVQ-w3 记录 PPL 为 `7.2643`、历史 GPTVQ-w3-agent MMLU 参考为 `0.7321`。

---

## 3. R1 的精确算法与模块组成

### 3.1 R1 是什么

R1 不是单一超参跑出来的整网，而是 **4 个纯 PTQ 全量分量模型（C3、W4A、V5F、V5A）按“层区间 + 模块角色”拼装**出来的模型。每个 Linear 模块的码本、缩放、索引**原样拷贝**自其中某一个分量，不做任何数值二次加工。

全模型共 **496 个量化 Linear 模块**（模块键名形如 `model.language_model.layers.<L>.<short>`）：

- 第 16~31 层（16 层）共 124 个 Linear：12 个线性注意力层 ×（5 个 `linear_attn.*` + 3 个 `mlp.*`）= 96，4 个全注意力层 ×（4 个 `self_attn.*` + 3 个 `mlp.*`）= 28，合计 124。
- 其余 48 层（第 0~15、32~63 层）共 372 个 Linear：
  - 注意力模块 228 个 = 36 个 `linear_attn` 层 × 5 + 12 个 `self_attn` 层 × 4；
  - `mlp.gate_proj` 48 个、`mlp.up_proj` 48 个（合计 96 个）；
  - `mlp.down_proj` 48 个。

**R1 模块来源分配规则（必须 100% 一致）：**

| 层范围 | 模块角色 | 模块数 | 来源分量 |
|---|---|---:|---|
| 第 16~31 层 | 全部 Linear（不分子模块） | 124 | **C3** |
| 其余 48 层（`[0..15] + [32..63]`） | 注意力模块（名字含 `linear_attn` 或 `self_attn`） | 228 | **V5F** |
| 其余 48 层 | `mlp.down_proj` | 48 | **V5A** |
| 其余 48 层 | `mlp.gate_proj` 与 `mlp.up_proj`（剩余未覆盖的 MLP） | 96 | **W4A**（作为 default 底座自然覆盖） |

### 3.2 四个底层纯 PTQ 分量的公共设置

四个分量都由 `scripts/run_pure_ptq_quant.py` 产出，在 `run_config.json` 中 `recipe` 部分公共项完全相同：

- `wbits=3.0`、`vq_dim=2`、`groupsize=4096`（经 `VQQuantizer.get_groupsize` 解析后实际码本列组宽为 `columns_per_group=256`、行组高 `rows_per_group=16`，即每 16 行 × 256 列共享一套 64 个二维质心）。
- `scale_blocksize=64`、`scale_norm="max"`、`scale_domain="log"`、`scale_n_bits=16`（`<16` 才会量化 log scale，16 时保留连续缩放，导出时统一转 FP16）。
- `codebook_bitwidth=8`（质心 INT8 量化）、`kmeans_iters=100`、`kmeans_init_method="mahalanobis"`、`include_m_step=True`。
- `hessian_weighted_lookups=True`、`reassign_rounds=0`、`refine_steps=0`。
- GPTQ 查表走原版 `g.fasterquant` 分支：`gptq_comp_lookup=False`、`gptq_lookup_metric="orig"`、`actorder=False`、`static_groups=False`、`use_vq=True`。
- 校准数据：WikiText-2 `train`（`datautils.get_loaders("wikitext2", nsamples=N, seed=0, model=..., seqlen=2048)`），`n_sel=32`（`seed+1000` 生成并与训练集去重，仅当 `refine_steps>0` 时才用于选择 checkpoint；本方案 `refine_steps=0` 不用）。
- 索引优化均使用**训练 Hessian `H_train_cpu`**（不是选择集 Hessian），加阻尼 `H_obj = H + damp * mean(diag(H)) * I`，冻结 C 和 S，只优化索引。

### 3.3 四个分量差异参数表（精确复刻必须逐项一致）

| 参数（CLI 名） | **C3** | **W4A** | **V5F** | **V5A** |
|---|---|---|---|---|
| `--nsamples`（校准样本数） | `128` | `256` | `256` | `256` |
| `--true-sequential` | **不传**（False） | **传**（True） | **传**（True） | **传**（True） |
| `--percdamp`（GPTQ 阻尼） | `0.01` | `0.025` | `0.025` | `0.03` |
| `--blocksize`（GPTQ 列块） | `128` | `128` | **`64`** | `128` |
| `--index-opt-method` | **`jacobi`** | **`gs`** | **`gs`** | **`gs`** |
| `--index-opt-sweeps`（轮数） | `8` | `12` | `16` | `16` |
| `--index-opt-damp` | `0.05` | `0.06` | `0.1` | `0.1` |
| 索引优化代码实现 | `mix_quant/index_opt.py`（Jacobi 提议 + float64 差值验收、二分回退） | `mix_quant/index_opt_gs.py`（精确 Gauss-Seidel 坐标下降，只接受 `dl<0`） | 同 W4A | 同 W4A |

共同显式参数：`--fwd-batch-size 4`、`--h-batch-size 4`、`--n-sel 32`、`--seed 0`、`--scale-n-bits 16`、`--refine-steps 0`、`--kmeans-iters 100`、`--num-layers 64`、`--ckpt-every 4`、`--min-free-gib 7.0`、`--idx-agent-ratio 0.0`。

**两个必须知道的细节（机器人最容易踩坑处）：**
1. **C3 的历史 `run_config.json` 里 `args` 没有 `index_opt_method` / `gptq_comp_lookup` 等键**：C3 是在这些参数加进脚本之前跑的，行为等同于当前默认的 `--index-opt-method jacobi`（且 `idx_agent_ratio=0`、`gptq_comp_lookup=False`）。当前脚本 `--resume` 会断言磁盘上的旧 `run_config.json` 与新算出的 `run_cfg` **完全相等**，因此**绝不要对历史旧 work 目录（尤其 C3 目录）直接执行 `--resume`**。从零复刻请使用**全新的 work 目录**。
2. **校准集指纹自检**：相同 `model-path`、相同离线 WikiText-2 缓存和 seed 下，首次启动后生成的 `run_config.json` 里应包含以下哈希，跑长任务前先核对：
   - `nsamples=128`（C3）：`train_ids_sha == "acd9ea8bc9202119"`
   - `nsamples=256`（W4A/V5F/V5A）：`train_ids_sha == "53deb3eb751e234f"`
   - 四者共同：`sel_ids_sha == "14921f1258c52217"`。
   若哈希不一致，立即停止并检查 tokenizer、`datautils` 路径和离线数据集缓存，不要继续浪费 5 小时 GPU 时间。

### 3.4 四个分量整网参考指标与耗时（用于分量级验收）

| 分量 | 整网参考 Wiki PPL | 整网参考 OOD PPL | 整网参考 MMLU-Pro | 单卡 RTX 5090 全量耗时参考 |
|---|---:|---:|---:|---|
| C3 | 7.1958 | 3.5845 | 0.7050 | 17,825 s（约 4h57m） |
| W4A | 7.2651 | 3.5416 | 0.7443 | 16,686 s（约 4h38m） |
| V5F | 7.2288 | 3.5534 | — | 17,875 s（约 4h58m，6 任务并行实测） |
| V5A | 7.2268 | 3.5548 | — | 18,762 s（约 5h13m，6 任务并行实测） |

注：历史耗时是在未安装 `causal_conv1d` / `flash-linear-attention` 的环境下测得的（transformers 对 GDN 层回退到参考 PyTorch 实现，日志里会出现 `causal_conv1d_fn is falling back` 警告，这是**正常现象且必须与当年数值路径保持一致，不要临时去 pip 安装这两个包**，否则前向数值核改变可能带来微小差异）。

---

## 4. 代码、环境与现存资产清单

### 4.1 环境与 Python 依赖

- 工作区根目录：`ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix`
- 量化 / PPL 评测解释器：`$ROOT/.venv/bin/python`（Python 3.12，基于 `/data/miniforge3/envs/yuhui_aqlm` 的 `--system-site-packages` 虚拟环境，torch `2.14.0+cu130`，transformers `5.20.2`，含 `safetensors`；注意该 `.venv` 内也已装 `markdown2`、`weasyprint` 等文档工具）。
- 量化脚本运行必需的 `PYTHONPATH`：
  `export PYTHONPATH=/data/yuhui/soft/GPTVQ_AQLM_Mix:/data/yuhui/soft/GPTVQ_AQLM_Mix/gptvq_quant/gptvq`
  （其中 `gptvq` 包在 `$ROOT/gptvq_quant/gptvq` 下，包含原版 `gptq.py`、`vq_quant.py`、`datautils.py` 等。）
- WikiText-2 离线缓存已存在于 `/home/aiuser/.cache/huggingface/datasets/Salesforce___wikitext/...`；运行时必须设 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`。
- 推理 / 测速 / MMLU 用解释器：`/data/yuhui/envs/yuhui_gptvq/bin/python`。
- vLLM GPTVQ 插件目录：`PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm`。
- 官方 PPL 评测包：`PPL_CODE=/data/yuhui/soft/ppl_eval_package/code`（评测脚本内部会 `sys.path.insert` 并 `os.chdir` 到该目录）。
- MMLU-Pro Docker 镜像：`harbor.xffuture.com/llm-optimize-algo/lmeval_test:v0.0.2`（脚本自动 `docker run`，本机已有或已跑通过）。

### 4.2 关键代码文件清单（均已核对存在）

- 主量化：`scripts/run_pure_ptq_quant.py`（逐层捕获输入/Hessian、支持跨层用量化后模型传播 `train_in`、层内 `true_sequential` 分 4 组重新采集 H、断点存 `state_hidden.pt` 与 `v1_shards/layers_XXXX.safetensors`）。
- 算法核心：
  - `mix_quant/engine.py`：`Recipe` 定义、`make_quantizer`、调用 `g.fasterquant` 与索引优化入口。
  - `mix_quant/index_opt_gs.py`：精确 GS 索引优化（`optimize_indices_gs`）。
  - `mix_quant/index_opt.py`：Jacobi 提议 + float64 精确验收（`optimize_indices_hessian`）。
  - `mix_quant/packed.py`：`PackedVQWeight`（反量化与存储格式转换）。
  - `gptvq_quant/gptvq/vq_quant.py`、`gptq.py`：原版 GPTVQ 量化与 `lut_m_step`。
  - `gptvq_quant/compress_export.py`：把中间 v1 格式压缩打包为线上 GPTVQ v2 格式。
- 组装与导出：
  - `scripts/assemble_and_compress.py`：把 `work/v1_shards` 合成 v1 全量并调用 `compress_export.py` 生成 `-v2` 部署目录。
  - `scripts/build_hybrid_v2.py`：CPU 按 `assign.json` 从多个 v2 目录拷贝模块张量拼成混合 v2 模型。
- 评测：
  - `scripts/verify_final_v2_ppl_ood.py`：最终目录 Wiki PPL + OOD PPL 权威复测。
  - `scripts/eval_v2_hybrid_ppl.py`：不落盘、内存里混合多个 v2 源直接测 Wiki PPL（用于分层/分角色快速筛选）。
  - `scripts/run_mmlu_pro_one.sh`：起 vLLM 服务 + Docker `lm_eval` 测 1400 题 MMLU-Pro，结束自动清理服务进程组。
  - `scripts/bench_gptvq_speed.py`：vLLM 推理速度测试（TPOT/TTFT/吞吐）。

### 4.3 磁盘清理后的资产现状（重要，别引用已删除路径）

- **现存 v2 目录**（本目录总占用目前约 115 GiB）：
  - `eval_models/V5A_n256_p03_gs16d10-v2`（R1 的 `down_proj` 来源，保留）
  - `eval_models/V5F_n256_p025_bs64_gs16d10-v2`（R1 的外层注意力来源，保留）
  - `eval_models/Qwen3.8-27B-GPTVQ-w3-B0-s4-bf16emb`（B0 基线，保留用于测速/基线对比）
  - Wave5 未用于 R1 的 4 个候选分量：`V5B_n192_p025_gs20d10-v2`、`V5C_n128_p03_gs16d02-v2`、`V5D_n128_p02_gs16d10-v2`、`V5E_n128_p03_gs16d10_ag15-v2`（2026-12-30 档 1 清理时保留，供后续混合探索备用）。
- **已删除的目录/文件**（不要在脚本里假定它们存在）：
  - 早期已删：`eval_models/W4A-v2`、`eval_models/W3F_seq_base_gs10s16-v2`、`eval_models/C3_s16_idx8d05-v2` 等旧 `-v2` 目录；所有历史 `work/` 下的 `v1_shards/`、`v1_full/`、`state_hidden.pt`。各历史 `work/` 下的 `run_config.json` 和 `layers_log.jsonl`（逐层 JSON 记录）仍在；但**所有历史 `.log` 文本日志（含 `run.log`、`launcher.log` 等共 332 个）已于 2026-12-30 应用户要求全部清理**，历史超参和指标请直接查 `run_config.json` 和 `layers_log.jsonl`（未来新跑复刻任务会重新生成新的 `work/run.log`）。
  - 2026-12-30 档 1 清理删除（用户批准）：
    - `eval_models/HYB5_R1-v2`（与正式 R1 逐字节重复的副本）及 `eval_models/HYB5_R2-v2`、`HYB5_R3-v2`、`HYB5_R4-v2`（第 2~4 名落选混合件；它们的来源 `top2/3/4_assign.json` 只用 M09 + V5A + V5F，如需可 12 秒重新组装）；
    - `results/layer_blocks/` 与 `results/layer0_validation/` 下全部 `*.pt` 早期验证权重张量（对应 `summary.json`、`layer_metrics.json` 及 `results/VALIDATION_REPORT.md` 均已保留）；
    - `cache/module_hessians/`、`cache/gptq_bases_idxopt/`、`cache/combo_gptq_bases/`（早期模块实验缓存，不在 R1 链路中使用；`cache/wiki_test_ids.pt` 保留）。
- **`results/hyb_M09_assign.json` 已失效**：它引用的 `default=W4A-v2` 和 `W3F-v2`、`C3-v2` 三个源目录已被删除，**不要直接用它重跑组装**。
- **`results/hyb_RoleMixR1_assign.json` 当前仍完全有效**：它的 `default` 指向现存的 M09 交付模型目录，两条 `overrides` 分别指向现存的 `V5F...-v2` 和 `V5A...-v2`。用它重跑组装可以**逐字节复刻**当前 R1。

---

## 5. 复刻路径 A：12 秒字节级复刻当前 R1（最快、100% 精确）

适用场景：用户想验证“R1 是怎么来的”，或者当前磁盘资产仍在、只需要快速产出一个和交付件完全一样的 R1 副本。

直接运行以下命令（全程 CPU，无需 GPU）：

```bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY=$ROOT/.venv/bin/python
M09_DIR=/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s
OUT_DIR=${1:-/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-RoleMixR1-repro-test}
cd "$ROOT"

# 1) 重新生成一个自包含的 assign json（default=M09 成品，覆盖外48层注意力和down_proj）
cat > /tmp/r1_repro_assign.json <<EOF
{
  "default": "$M09_DIR",
  "overrides": [
    {
      "layers": $(python3 -c "import json; print(json.dumps(list(range(0,16))+list(range(32,64))))"),
      "sub": ["linear_attn", "self_attn"],
      "source": "$ROOT/eval_models/V5F_n256_p025_bs64_gs16d10-v2"
    },
    {
      "layers": $(python3 -c "import json; print(json.dumps(list(range(0,16))+list(range(32,64))))"),
      "sub": ["mlp.down_proj"],
      "source": "$ROOT/eval_models/V5A_n256_p03_gs16d10-v2"
    }
  ]
}
EOF

# 2) 组装（--template 提供非量化张量和配置/分词器文件）
CUDA_VISIBLE_DEVICES="" "$PY" scripts/build_hybrid_v2.py \
  --template "$M09_DIR" \
  --assign-json /tmp/r1_repro_assign.json \
  --out-dir "$OUT_DIR"

# 3) 清理 template 带过来的旧文档/旧 SHA 文件，重新生成新目录的 SHA256SUMS.txt
rm -f "$OUT_DIR/README.md" "$OUT_DIR/QUANTIZATION_SUMMARY.json" "$OUT_DIR/SHA256SUMS.txt"
(cd "$OUT_DIR" && sha256sum model.safetensors > SHA256SUMS.txt)
cat "$OUT_DIR/SHA256SUMS.txt"
```

**预期验收**：
- 打印哈希应为 `05ce4748b8ac5562abe2e59f3bca4910d8e134e7c67421df5828881d79e2baee`（与交付件逐字节一致）；
- `model.safetensors` 大小 `17539245944` 字节；
- 新目录是独立新产出，不会覆盖官方交付目录。验证完若不需要保留，再由用户确认后清理。

> 注意：`build_hybrid_v2.py` 会把 `--template` 目录下除 `model.safetensors` 以外的**所有文件**（包括旧 `README.md`、旧 `QUANTIZATION_SUMMARY.json`、旧 `SHA256SUMS.txt`）原样拷过去。正式产出新交付模型时，务必按上面方式删掉旧说明并重写新模型的 `README.md` 和 `SHA256SUMS.txt`。

---

## 6. 复刻路径 B：从零全量量化四个分量再组装 R1（完全重新计算）

适用场景：换新机器、旧分量产物全部不可用，或用户要求“完全从头跑一遍 R1 量化流程”。

### 6.1 总体资源预估

- 单卡要求：RTX 5090（32GB 显存）实测可单卡跑一个分量（`--min-free-gib 7.0`）；CPU 内存需放下一份 BF16 模型（约 55GB）及中间张量。
- 单分量耗时：约 **4.6~5.2 小时**。4 个分量在 **4 张空闲卡并行**墙钟约 **5~5.5 小时**；单卡串行约 **19.8 小时**。
- 每个分量 `-v2` 输出约 **17.5 GB**（4 个共约 70 GB），另有中间 `v1_shards` 和 `v1_full` 临时占用，建议预留 **250 GB** 以上磁盘空间。当前 `/data` 空间充足，但动手前仍建议 `df -h /data` 检查。

### 6.2 并行启动四个纯 PTQ 分量（推荐方式）

下面脚本假定已选好 4 张物理卡（示例 `0,1,2,3`，执行前**必须先 `nvidia-smi` 确认空闲**，严禁填 6 或 7），并且全部使用**全新的输出根目录** `repro_r1_full`（避免 `--resume` 撞上历史 `run_config.json` 键不一致）：

```bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
OUT_ROOT="$ROOT/repro_r1_full"
mkdir -p "$OUT_ROOT/logs"

# 物理卡号 -> 逻辑 device 映射规则：用 CUDA_VISIBLE_DEVICES 选卡，脚本内统一写 --device cuda:0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPATH="$ROOT:$ROOT/gptvq_quant/gptvq"

COMMON=(--model-path /data/models/Qwen3.8-27B --num-layers 64
        --fwd-batch-size 4 --h-batch-size 4 --n-sel 32 --seed 0
        --refine-steps 0 --scale-n-bits 16 --kmeans-iters 100
        --idx-agent-ratio 0.0 --ckpt-every 4 --min-free-gib 7.0
        --device cuda:0 --resume)

# 后台启动 4 个分量，每个绑定一张物理卡
run_one() {
  local gpu="$1" tag="$2"; shift 2
  local wdir="$OUT_ROOT/$tag/work"
  mkdir -p "$wdir"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PY" scripts/run_pure_ptq_quant.py \
    --work-dir "$wdir" "${COMMON[@]}" "$@" \
    > "$OUT_ROOT/logs/${tag}.launcher.log" 2>&1 &
  echo "$tag pid=$! gpu=$gpu work_dir=$wdir"
}

run_one 0 C3  --nsamples 128 --percdamp 0.01  --blocksize 128 --index-opt-method jacobi --index-opt-sweeps 8  --index-opt-damp 0.05
run_one 1 W4A --nsamples 256 --percdamp 0.025 --blocksize 128 --true-sequential --index-opt-method gs --index-opt-sweeps 12 --index-opt-damp 0.06
run_one 2 V5F --nsamples 256 --percdamp 0.025 --blocksize 64  --true-sequential --index-opt-method gs --index-opt-sweeps 16 --index-opt-damp 0.1
run_one 3 V5A --nsamples 256 --percdamp 0.03  --blocksize 128 --true-sequential --index-opt-method gs --index-opt-sweeps 16 --index-opt-damp 0.1
```

**启动后 15 分钟内的自检（必做）**：
1. 检查四个 `work/run_config.json` 是否已生成，`train_ids_sha` / `sel_ids_sha` 是否符合第 3.3 节给出的期望值；
2. `tail` 各自 `work/run.log`，确认 Layer 0 已开始跑 GS / Jacobi sweep，损失在下降（GS 日志 `gs-opt sweep k: loss=...` 单调下降）；
3. 中断恢复：若某进程意外退出，用**完全相同的命令和相同 `--work-dir`** 重新启动（带上 `--resume`）即可从最近 `ckpt_every=4` 层的 `state_hidden.pt` 继续。不要在跨层中断后指望只从单层重算（因为跨层 `train_in` 依赖前序量化层传播，`state_hidden.pt` 已保存了准确的层输入状态）。

### 6.3 分量导出为 GPTVQ v2 目录

四个分量的 `work/QUANT_DONE.json` 都生成、`v1_shards/layers_0000.safetensors` ~ `layers_0063.safetensors` 齐全后，执行导出（纯 CPU 过程，建议串行跑以免内存峰值叠加）：

```bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
OUT_ROOT="$ROOT/repro_r1_full"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

for tag in C3 W4A V5F V5A; do
  wdir="$OUT_ROOT/$tag/work"
  test -f "$wdir/QUANT_DONE.json"
  ls "$wdir/v1_shards/layers_"*.safetensors | wc -l | grep -qx 64
  CUDA_VISIBLE_DEVICES="" "$PY" scripts/assemble_and_compress.py \
    --work-dir "$wdir" \
    --final-dir "$OUT_ROOT/${tag}-v2" \
    --expected-layers 64 \
    --orig /data/models/Qwen3.8-27B
  # 验证 v2 目录正确后，可删除较大的临时反量化目录 v1_full 腾空间
  test -s "$OUT_ROOT/${tag}-v2/model.safetensors"
  rm -rf "$wdir/v1_full"
done
```

> 磁盘管理纪律：**验收全部完成前，保留四个分量的 `-v2` 目录（或至少保留 `work/v1_shards`）**。之前就是因为删了 C3/W4A/W3F 的 `-v2` 和 `v1_shards`，导致旧组装 JSON 无法直接重跑。四个分量全量导出后各跑一次 `verify_final_v2_ppl_ood.py`（见第 7 节），Wiki PPL 应落在第 3.4 节参考值附近（如 C3 ≈ 7.1958、W4A ≈ 7.2651、V5F ≈ 7.2288、V5A ≈ 7.2268）。

### 6.4 从四个新分量组装 R1（不依赖 M09 成品目录的自包含方式）

下面这份配置只用四个新分量目录（默认 W4A 铺底，规则互不重叠、顺序无关），不需要 M09 或 0455：

```bash
set -euo pipefail
ROOT=/data/yuhui/soft/GPTVQ_AQLM_Mix
PY="$ROOT/.venv/bin/python"
OUT_ROOT="$ROOT/repro_r1_full"
ASSIGN_JSON="$OUT_ROOT/assign_R1_from4.json"

python3 - <<EOF
import json
outer48 = list(range(0, 16)) + list(range(32, 64))
spec = {
    "default": "$OUT_ROOT/W4A-v2",
    "overrides": [
        {"layers": outer48, "sub": ["linear_attn", "self_attn"], "source": "$OUT_ROOT/V5F-v2"},
        {"layers": outer48, "sub": ["mlp.down_proj"], "source": "$OUT_ROOT/V5A-v2"},
        {"layers": list(range(16, 32)), "source": "$OUT_ROOT/C3-v2"}
    ]
}
open("$ASSIGN_JSON", "w").write(json.dumps(spec, indent=2))

# 自检每个模块映射后的来源数量
import sys
sys.path.insert(0, "/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s")
cfg = json.load(open("$OUT_ROOT/W4A-v2/vq_config.json"))
from collections import Counter
cnt = Counter()
for full_name in cfg["quantized_modules"]:
    parts = full_name.split(".")
    li = int(parts[3]); short = ".".join(parts[4:])
    src = spec["default"]
    for ov in spec["overrides"]:
        if li in ov["layers"] and (not ov.get("sub") or any(s in short for s in ov["sub"])):
            src = ov["source"]
    for tag in ("W4A", "V5F", "V5A", "C3"):
        if src.endswith(f"/{tag}-v2"):
            cnt[tag] += 1
print("module count per source:", dict(cnt))
assert dict(cnt) == {"W4A": 96, "V5F": 228, "V5A": 48, "C3": 124}, cnt
EOF

TS=$(date +%Y%m%d-%H%M)
FINAL_DIR="$OUT_ROOT/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-RoleMixR1-repro-fastGEMV-${TS}-asm12s"
CUDA_VISIBLE_DEVICES="" "$PY" scripts/build_hybrid_v2.py \
  --template "$OUT_ROOT/W4A-v2" \
  --assign-json "$ASSIGN_JSON" \
  --out-dir "$FINAL_DIR"

rm -f "$FINAL_DIR/README.md" "$FINAL_DIR/QUANTIZATION_SUMMARY.json" "$FINAL_DIR/SHA256SUMS.txt"
(cd "$FINAL_DIR" && sha256sum model.safetensors > SHA256SUMS.txt)
```

### 6.5 从零重量化的验收标准（区分“数值等价”与“字节一致”）

- **路径 A（复用已有分量组装）**：可以保证 `model.safetensors` 的 SHA-256 与 `05ce4748...` **逐字节一致**。
- **路径 B（重新跑 20 GPU·小时的全量 PTQ）**：虽然代码、`seed=0`、校准集和全部超参完全一致，但 GPU 上的浮点矩阵运算 / Adam M-step 梯度累加存在非确定性，极小的浮点抖动偶尔会让两个非常接近的候选索引发生翻转，因此**重新量化出的 `model.safetensors` 不保证 SHA-256 逐字节相同**。合理的“完全复刻量化效果”验收标准是：
  1. 模块来源分配计数严格为 `C3=124, V5F=228, W4A=96, V5A=48`（合计 496）；
  2. 部署格式、张量形状、`embed_tokens`/`lm_head` BF16 完全一致，`model.safetensors` 字节数精确为 `17539245944`；
  3. **WikiText-2 PPL ≈ 7.1598（建议容差 ±0.002 内）**、**OOD PPL ≈ 3.5413（±0.005 内）**；
  4. **MMLU-Pro ≈ 0.7400**，与 M09/B0 基线相比不低于标准误覆盖范围（标准误约 ±0.0114）。

---

## 7. 标准评测与测速命令

### 7.1 WikiText-2 PPL 与 OOD PPL（最终交付目录权威口径）

注意：脚本内部会 `os.chdir` 到 `/data/yuhui/soft/ppl_eval_package/code`，传入路径请一律用**绝对路径**。下面示例假设物理卡为 0（先用 `nvidia-smi` 确认空闲）：

```bash
cd /data/yuhui/soft/GPTVQ_AQLM_Mix
export PYTHONPATH=/data/yuhui/soft/GPTVQ_AQLM_Mix:/data/yuhui/soft/GPTVQ_AQLM_Mix/gptvq_quant/gptvq
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/verify_final_v2_ppl_ood.py \
  --model-dir /绝对路径/你的模型目录 \
  --orig-path /data/models/Qwen3.8-27B \
  --device cuda:0 \
  --out-json /绝对路径/ppl_ood_result.json
```

- 输出 JSON 含 `wiki_ppl` 和 `ood_ppl` 两个字段。
- 口径：Wiki PPL 用 `qwen.qwen_eval` 官方 `datautils.get_loaders("wikitext2", nsamples=8, seed=0, seqlen=2048)` 非重叠 145 窗；OOD 由 `scripts/eval_ood_nll.py` 的 `build_ood_tokens(model, 24, 2048)` 生成（代码 + 中文技术文档 24 窗）。
- 耗时：单卡约 5~10 分钟。不要用 transformers 滑窗重叠 PPL 等其他口径替代后再直接比数。

### 7.2 内存中混合筛选 PPL（不落盘测多个分层/角色组合）

`scripts/eval_v2_hybrid_ppl.py` 用于在**不需要重新组装落盘**的情况下快速比较多个混合规则。

- `--models "M09=/abs/dir1,W4A=/abs/dir2,..."`：左边 `M09` / `W4A` 是**逻辑 tag**。
- `--jobs-json` 文件是一个 list，每个元素：
  ```json
  {
    "tag": "job1_name",
    "base": "M09",
    "overrides": [
      {"source": "W4A", "layers": [0, 1], "sub": ["mlp.down_proj"]}
    ]
  }
  ```
  **极易混淆的区别**：在这里 `base` 和 `overrides[].source` 填的是**逻辑 tag**（必须在 `--models` 里出现过）；而在 `build_hybrid_v2.py` 的 `assign.json` 里，`default` 和 `source` 填的是**目录绝对路径**。且 `ov.layers` 不传时默认 `range(64)`，`ov.sub` 不传或空列表表示该层全部量化模块；规则按顺序覆盖，后写的覆盖先写的。

运行命令：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/eval_v2_hybrid_ppl.py \
  --models "M09=/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s,V5F=/data/yuhui/soft/GPTVQ_AQLM_Mix/eval_models/V5F_n256_p025_bs64_gs16d10-v2" \
  --jobs-json /绝对路径/jobs.json \
  --orig-path /data/models/Qwen3.8-27B \
  --device cuda:0 \
  --out-json /绝对路径/hyb_ppl.json
```

**防 OOM 经验（血泪教训，务必遵守）**：
- 同一进程**最多跑 4 个 job 就换新进程**（继续跑显存碎片会在后续 job 触发 CUDA OOM；已写出的 `out-json` 会保留已完成项，重跑相同 `--out-json` 会自动跳过已有 `tag` 断点续测）。
- 同时并行运行的筛选进程**不要超过 3 个**（每个进程要加载一份 BF16 模型 + 各源 packed 权重，6 个并发曾被系统 RAM OOM killer 杀掉）。

### 7.3 推理速度测试（与 B0 同卡背靠背）

使用推理专用环境 `/data/yuhui/envs/yuhui_gptvq/bin/python`，环境变量必须带全（少 `TORCH_EXTENSIONS_DIR` 或 `VLLM_USE_FLASHINFER_SAMPLER` 会导致重新编译或 sampler 报错）：

```bash
PLUGIN_DIR=/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=/usr/local/cuda-13.0/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH
export PYTHONPATH="$PLUGIN_DIR"
export TORCH_EXTENSIONS_DIR="$PLUGIN_DIR/.cache/torch_extensions"
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# 在同一物理卡（示例 1 号卡，先确认空闲）先测新模型、后测 B0，背靠背执行
CUDA_VISIBLE_DEVICES=1 /data/yuhui/envs/yuhui_gptvq/bin/python /data/yuhui/soft/GPTVQ_AQLM_Mix/scripts/bench_gptvq_speed.py \
  --model /绝对路径/新模型目录 --skip-ppl --output /绝对路径/speed_new.json

CUDA_VISIBLE_DEVICES=1 /data/yuhui/envs/yuhui_gptvq/bin/python /data/yuhui/soft/GPTVQ_AQLM_Mix/scripts/bench_gptvq_speed.py \
  --model /data/yuhui/soft/GPTVQ_AQLM_Mix/eval_models/Qwen3.8-27B-GPTVQ-w3-B0-s4-bf16emb --skip-ppl --output /绝对路径/speed_B0.json
```

默认测 `input_lens=1024,2048`、`concurrencies=1,4,8`、`repeats=3`、128 输出 token、`TRITON_ATTN`、开 CUDA Graph。单模型约 3 分钟。关注 c1/1024 的 `tpot_ms` 和端到端 `output_tok_s`；`c8/2048` 偶尔出现约 3.8~4% 的 TPOT 差异但 TTFT 更低、吞吐差在 0.5%~2.6% 内，属于首进程预填充/调度波动，可在 README 中如实记录并说明格式与 kernel 完全一致。

### 7.4 MMLU-Pro 测试（严格按指定说明文档）

测试方法依据：`/mnt/nfsdata/heyingcai/MMLU-Pro测试说明.md`（如需先核对口径可读该文件，但不要擅自改动 `--limit 100`、`--apply_chat_template` 或指标名）。

直接调用封装好的脚本：

```bash
bash /data/yuhui/soft/GPTVQ_AQLM_Mix/scripts/run_mmlu_pro_one.sh \
  /绝对路径/模型目录 \
  qwen38-my-model-served \
  8123 \
  2 \
  my_short_tag
# 参数依次是：模型绝对路径、served 名、端口、物理 GPU 号、结果短目录名
```

脚本行为与前置要求：
- 会检查目标端口未被占用、目标物理 GPU 空闲显存 `>= 28000 MiB`，不满足会直接退出（防止抢别人的卡）。
- 自动起 vLLM（`--quantization gptvq --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 12288 --attention-backend TRITON_ATTN`），然后用 Docker 镜像里的 `lm_eval` 跑 `mmlu_pro`，`--limit 100`（14 科共 1400 题）、`num_concurrent=32`，指标取 `exact_match,custom-extract` 和 `exact_match_stderr,custom-extract`。
- 结果目录：`/data/yuhui/soft/GPTVQ_AQLM_Mix/mmlu_pro_results/<short_tag>/`，汇总打印在脚本 stdout 末尾（也可查 `results_*.json`）。
- **耗时约 2.5~3 小时**。结束后脚本 trap 会自动清理它启动的 vLLM 进程组，不需要手工 `pkill`。

---

## 8. 把 R1 方法迁移到“其他模型”的指南

分两步判断：先看目标模型是否和 Qwen3.8-27B 同结构，再决定改多少代码。

### 8.1 情况 A：同架构模型（`Qwen3_5` 系列，`model.language_model.layers.*` 前缀、GDN + 全注意力混合）

Qwen3.8-27B 本身 `config.json` 是 `model_type="qwen3_5"`、`architectures=["Qwen3_5ForConditionalGeneration"]`（多模态条件生成外壳，文本层在 `model.model.language_model` 下）。

若新模型仍是同结构同命名：
- `run_pure_ptq_quant.py` 直接可用：改 `--model-path`、`--work-dir`、`--num-layers`（非 64 层时必须改）。
- 导出 `assemble_and_compress.py`：传 `--orig <新模型路径>` 和 `--expected-layers <新层数>`，但注意脚本第 45 行 `expected_modules` 写死了 `496`，只要层数或 linear_attn/self_attn 比例变化就会断言失败，需把该行改为动态期望模块数（见 8.2）。

### 8.2 情况 B：不同架构（普通 Qwen3/Qwen2/Llama 纯注意力、MoE、不同命名前缀）

下面这些硬编码点**已全部定位核对**，机器人接手时按表修改（建议新写通用版本或加参数，不要破坏第 5 节用于 Qwen3.8 复刻的默认路径）：

| 文件与位置 | 当前硬编码内容 | 换成通用模型需要怎么改 |
|---|---|---|
| `scripts/run_full_quantization.py` 的 `group_names_for_layer`（约 21 行起） | 只列 `linear_attn.in_proj_*` / `linear_attn.out_proj` 或 `self_attn.{k,v,q,o}_proj`，加 `mlp.{up,gate}_proj`、`mlp.down_proj` | 分组列表没包含的 Linear（如 MoE `mlp.experts.*`、额外投影）在 `true_sequential=True` 时**根本不会被量化**！必须按 `find_layers` 返回的实际模块名补全分组，保证所有 `full.keys()` 都被覆盖且只出现一次 |
| 同文件 `packed_to_export`（约 108 行） | `key = f"model.language_model.layers.{layer_idx}.{name}"` | 普通 CausalLM 的键名是 `model.layers.{i}.{name}`。改成从模型参数命名推断前缀（或传入 `key_prefix` 参数），并保证与 `orig` 模型 safetensors 的键名完全一致 |
| `scripts/run_pure_ptq_quant.py` 模型解析（约 170~195 行） | `ltypes = list(text.config.layer_types)`；`model.config.hidden_size`；`seqlen=2048` 固定 | 没有 `layer_types` 属性的模型用 `getattr(text.config, "layer_types", None)` 兜底；`hidden_size` 为 None 时取 `model.config.text_config.hidden_size`（`verify_final_v2_ppl_ood.py` 里已有这段兜底写法可参考） |
| `scripts/assemble_and_compress.py`（第 20、45、48、111 行） | `expected_modules = 48*8 + 16*7`（496）断言；要求 `--orig` 下存在 `model.safetensors.index.json`；`--expected-layers` 默认 64 | 去掉固定 496 断言，改为核对“每个 shard 的 `meta` 键集合与层内实际 `find_layers` 数量一致，且总量等于预期量化 Linear 数”；兼容无 index 的单文件 `model.safetensors`；传正确的 `--expected-layers` 和 `--orig` |
| `scripts/build_hybrid_v2.py`（`src_for` 内） | `li = int(parts[3])`、`short = ".".join(parts[4:])`、默认 `layers=list(range(64))` | 对 `model.layers.0.xxx` 来说 `parts[3]` 恰好是 0 但 `parts[4:]` 会漏掉第一段 `mlp` / `self_attn`！改为定位 `"layers"` 所在的下标 `idx = parts.index("layers")`，`li=int(parts[idx+1])`、`short=".".join(parts[idx+2:])`，默认层数改为 `max_layer+1` |
| `scripts/verify_final_v2_ppl_ood.py` 和 `scripts/eval_v2_hybrid_ppl.py` | `import qwen as qmod`（来自 `ppl_eval_package/code`）、`parts[3]`、`range(64)`、`name = f"model.language_model.layers.{li}.{short}"` | 这三处同样按 `"layers"` 下标解析；`range(64)` 改为层数参数；非 Qwen 模型的 PPL 加载器不能直接用 `qwen.qwen_eval`（需换对应模型实现或通用 PPL 计算脚本），否则加载模型或 token 分布口径不对 |

### 8.3 算法层面的迁移注意：16~31 层区间不一定适合新模型

- **四个配方的超参（C3/W4A/V5F/V5A）可以原样照搬**，它们只是 PTQ 超参数组合。
- **但 R1 的“第 16~31 层用 C3”是在 64 层 Qwen3.8 上专门筛出来的**。原因：C3 低阻尼降 Wiki PPL 很猛但整网用会伤 MMLU（掉到 0.7050），而 16~31 层恰好是对 Wiki PPL 收益最大、对通用能力副作用可控的区段。
- 换到层数不同的模型（比如 36/48/80 层），**不要盲抄 `[16..31]`**，建议流程：
  1. 先跑完四个整网纯 PTQ 分量并导出 v2；
  2. 用第 7.2 节的 `eval_v2_hybrid_ppl.py` 在内存里筛几组层区间（例如按深度比例尝试总层数的 `[0.25D, 0.5D)` 附近上下平移 4~8 层的 6~10 组候选），每次 1 个进程、单进程最多 4 个 job；
  3. 选出 PPL 最低且不异常的 1~2 个组合组装落盘，再跑第 7.1 节最终目录复测、第 7.4 节 MMLU-Pro（与未量化基线或官方 GPTVQ-w3 基线对比）和第 7.3 节同卡背靠背测速。
- 新模型的校准 token 由 `get_loaders(..., model=args.model_path)` 用新模型 tokenizer 重新编码，因此 `train_ids_sha` 和旧 Qwen3.8 的哈希不同是正常的，关键是四次运行之间 `seed`、`seqlen=2048` 和 WikiText-2 源数据一致（`nsamples=128` 与 `256` 的前缀嵌套关系由 GPTVQ 原版 `get_loaders` 保证）。

---

## 9. 常见坑速查表

| 现象 / 报错 | 原因 | 正确处理 |
|---|---|---|
| 改了 `CUDA_VISIBLE_DEVICES=3`，脚本却报找不到 `cuda:3` 或 OOM 在别的卡 | 环境变量已经重映射了设备编号 | 用 `CUDA_VISIBLE_DEVICES=N` 选物理卡时，脚本参数固定写 `--device cuda:0` |
| `--resume` 报 `Resume run_config mismatch!` | 用当前脚本去 resume 早期生成的旧 `work` 目录（如 C3 旧目录），`args` 字段数量不一致；或两次传的命令行参数不一致 | 全新复刻用全新 `work` 目录；断点续跑保持与上次完全相同的参数 |
| 混合组装报 `FileNotFoundError` / `safe_open` 失败 | `build_hybrid_v2.py` 的 `source` 填了逻辑 tag 而不是目录，或引用了已清理的旧 `-v2` 目录 | `assign.json` 的 `source` / `default` 必须是含 `model.safetensors` 的目录绝对路径；先 `ls` 确认存在 |
| 内存混合筛选跑到第 5~9 个 job CUDA OOM，或 6 个并行被系统 kill | 同进程累积显存碎片；单进程同时持有 BF16 模型 + 多个 packed 源，系统内存占用约 90GB/进程 | 每个子进程最多 4 个 job；总并发进程 ≤ 3；用相同 `--out-json` 自动跳过已完成 job |
| `build_hybrid_v2.py` 跑完目录里 README 和 SHA 写的是旧模型的名字 | 脚本会从 `--template` 复制所有非权重文件 | 正式交付前删除/重写 `README.md`、`QUANTIZATION_SUMMARY.json` 并重算 `SHA256SUMS.txt` |
| MMLU 脚本立刻退出：`refusing` | 端口已被占用，或指定 GPU 空闲显存 `< 28000 MiB` | 换未被占用的端口、换空闲且非 6/7 的 GPU（先 `nvidia-smi` 查） |
| 日志出现 `causal_conv1d_fn is falling back...` | `.venv` 未安装 `causal_conv1d` / `flash-linear-attention` | 正常，历史 R1/M09 全部分量都在该回退实现下产出，不要临时安装改变数值核 |
| PPL 数值和 README 对不上（差几个百分点以上） | 用了滑动重叠窗口或其他 tokenizer 口径，或者对 `-v2` 目录直接用了 HF 原生加载而没正确反量化替换 | 统一用第 7.1 节 `verify_final_v2_ppl_ood.py`（内部走官方 `ppl_eval_package` 的 `qwen_eval`） |

---

## 10. 一页速查：R1 复刻最小事实清单

- 原模型：`/data/models/Qwen3.8-27B`（`Qwen3_5ForConditionalGeneration`，64 层）。
- 四个分量 CLI 核心参数：
  - C3：`nsamples=128, true_seq=False, percdamp=0.01, blocksize=128, method=jacobi, sweeps=8, idx_damp=0.05`
  - W4A：`nsamples=256, true_seq=True, percdamp=0.025, blocksize=128, method=gs, sweeps=12, idx_damp=0.06`
  - V5F：`nsamples=256, true_seq=True, percdamp=0.025, blocksize=64, method=gs, sweeps=16, idx_damp=0.1`
  - V5A：`nsamples=256, true_seq=True, percdamp=0.03, blocksize=128, method=gs, sweeps=16, idx_damp=0.1`
  - 公共：`scale_n_bits=16, refine_steps=0, codebook_bitwidth=8, kmeans_iters=100, include_m_step=True, fwd_bs=4, h_bs=4, seed=0, n_sel=32`。
- 模块拼装：`default=W4A`；外 48 层（0~15、32~63）注意力取 `V5F`、`mlp.down_proj` 取 `V5A`；16~31 层全部取 `C3`。计数 `W4A=96, V5F=228, V5A=48, C3=124`（合计 496）。
- 目标指标：Wiki PPL `7.1598`、OOD PPL `3.5413`、MMLU-Pro `0.7400 ± 0.0114`、`model.safetensors` = `17,539,245,944` B、embed/lm_head BF16。
- 最快字节级复刻：直接跑第 5 节命令（复用现存 M09 + V5F-v2 + V5A-v2），SHA-256 应为 `05ce4748b8ac5562abe2e59f3bca4910d8e134e7c67421df5828881d79e2baee`。
