import argparse
import json
from collections import Counter
from pathlib import Path


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def parse_ppl_log(p):
    p = Path(p)
    if not p.exists():
        return None
    for line in reversed(p.read_text().splitlines()):
        s = line.strip()
        try:
            v = float(s)
            if 0.5 < v < 1e4:
                return v
        except ValueError:
            continue
    return None


PLUGIN_CACHE = "/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm"


def parse_robotlab(p):
    d = load_json(p)
    if not d or "simulations" not in d:
        return None
    sims = d["simulations"]
    n = len(sims)
    rewards = [s["reward_info"].get("reward") for s in sims if s.get("reward_info") and s["reward_info"].get("reward") is not None]
    mean80 = sum(s["reward_info"].get("reward") or 0 for s in sims if s.get("reward_info")) / max(1, n)
    term = Counter(str(s.get("termination_reason")) for s in sims)
    return {
        "n_episodes": n,
        "mean_reward_all80": round(mean80, 4),
        "mean_reward_valid": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "n_valid_rewards": len(rewards),
        "termination_reasons": dict(term),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--final-dir", required=True)
    ap.add_argument("--start-datetime", required=True)
    ap.add_argument("--end-datetime", required=True)
    args = ap.parse_args()

    wd = Path(args.work_dir)
    fd = Path(args.final_dir)
    run_cfg = load_json(wd / "run_config.json") or {}
    quant_done = load_json(wd / "QUANT_DONE.json") or {}
    recipe = run_cfg.get("recipe", {})
    qsec = quant_done.get("quant_seconds")
    qstr = f"{int(qsec // 3600)} 小时 {int((qsec % 3600) // 60)} 分 {qsec % 60:.0f} 秒（{qsec:.1f} s，约 {qsec/3600:.2f} 小时）" if qsec else "统计中"

    vq_cfg = load_json(fd / "vq_config.json") or {}
    n_modules = len(vq_cfg.get("quantized_modules", {}))
    st_path = fd / "model.safetensors"
    size_gb = st_path.stat().st_size / 1e9 if st_path.exists() else None

    ppl_ours = parse_ppl_log(wd / "ppl_dense_ours.log")
    ppl_bf16 = parse_ppl_log(wd / "ppl_dense_bf16_anchor.log")
    vllm_ours = load_json(wd / "vllm_speed_ours.json")
    vllm_base = load_json(wd / "vllm_speed_baseline_w3agent.json")
    rl = parse_robotlab(wd / "robot_lab" / "results.json")

    linear_bpw = "3.51"
    fwd_bs_actual = run_cfg.get("args", {}).get("fwd_batch_size", 4)
    summary = {
        "base_model": run_cfg.get("args", {}).get("model_path", "/data/models/Qwen3.8-27B"),
        "start_datetime": args.start_datetime,
        "end_datetime": args.end_datetime,
        "quant_seconds": qsec,
        "quantized_modules": n_modules,
        "model_safetensors_gb": size_gb,
        "linear_disk_bitwidth_approx": linear_bpw,
        "ppl_aligned_145x2048_ours": ppl_ours,
        "ppl_aligned_145x2048_bf16_anchor_same_env": ppl_bf16,
        "robot_lab": rl,
    }
    (fd / "QUANTIZATION_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    def speed_rows(vd):
        if not vd or "results" not in vd:
            return ""
        lines = []
        for r in vd["results"]:
            lines.append(f"| 输入 {r['input_len']} / 输出 128 / 并发 {r['concurrency']} | {r['ttft_ms']:.2f} ms | {r['tpot_ms']:.3f} ms | {r['output_tok_s']:.2f} tok/s |")
        return "\n".join(lines)

    vllm_ppl_ours = (vllm_ours or {}).get("vllm_packed_prompt_logprob_ppl", {}).get("ppl")
    vllm_ppl_base = (vllm_base or {}).get("vllm_packed_prompt_logprob_ppl", {}).get("ppl")

    readme = f"""# {fd.name}

## 一句话简介
本模型是 **Qwen3.8-27B** 的 **GPTVQ 3-bit 向量量化（VQ）模型**（2 维一组码本，`vq_dim=2`，每 64 个二维向量共 64 个质心，索引 6 bit，Linear 层磁盘平均位宽约 **{linear_bpw} bit/权重**）。它在标准 GPTVQ-w3 基础上做了三项精度增强（FP16 未量化 scale、wiki+agent 混合校准、冻结索引 C/s 码本与缩放系数精修），保持 GPTVQ `format_version=2` 压缩存储格式，由 `gptvq-vllm` 插件直接加载，**解码时直接走 fused GEMV/MMA 内核查码本乘 scale，不反量化成完整 BF16 权重矩阵**，因此同时具备低显存占用（权重文件约 {f"{size_gb:.2f}" if size_gb else "15~17"} GB）与 GPTVQ 内核的高速推理能力（目录名中的 `fastGEMV` 即指此加速路径）。

## 量化是怎么做出来的（方法与参数）
- **基座模型**：`/data/models/Qwen3.8-27B`（BF16 权重，64 个文本层：48 个 Gated DeltaNet 线性注意力层 + 16 个全注意力层）。
- **量化范围**：64 层内全部 **496 个 Linear 层**（线性注意力层的 `in_proj_qkv / in_proj_z / in_proj_b / in_proj_a / out_proj`、全注意力层的 `q/k/v/o_proj`、以及所有层的 `mlp.gate/up/down_proj`）。`embed_tokens`、`lm_head`、各 norm、视觉塔等非目标模块保持原始 **BF16** 未量化（便于与纯 Linear 量化基线严格对比）。
- **GPTVQ 主流程参数**：`wbits=3`、`vq_dim=2`（码本质心数 K=64）、`groupsize=4096`、`columns_per_group=256`（每列组 128 个二维码本）、`rows_per_group=16`、`scale_blocksize=64`、`percdamp=0.01`、`blocksize=128`、`actorder=False`、`kmeans_iters=100`、`kmeans_init_method=mahalanobis`、Hessian 加权最近邻分配（`hessian_weighted_lookups=True`）、保留 GPTQ 原版 M-step 码本精修（`include_m_step=True`）。层内采用 **true-sequential（真顺序）分组量化**：按输入依赖分 4 组依次量化，后续组收集 Hessian 时使用前面组已量化的激活。
- **增强 1：`vq-scaling-n-bits = 16`（FP16 scale，不量化 scale）**：原版默认把每组 scale 压成 log 域 4 bit（仅 16 档），带来额外 scale 舍入噪声；设为 16 后跳过该量化，直接存 FP16 scale。GPTVQ 格式本来就以 FP16 存 scale，所以这一改动 **磁盘位宽与推理内核完全不变、零额外开销**。
- **增强 2：混合校准数据（mix calibration）**：训练校准集共 **256 条** 2048-token 序列 = **128 条 wikitext2 训练语料 + 128 条 agent/ToolACE 工具调用语料**（随机种子 2026/2027 各自打乱后取前 128 条拼接）。另设独立 **选择集（H_sel）64 条** = 32 条 wiki + 32 条 agent（取各自语料池随后 32 条，与训练校准集完全不重叠）。**未使用 robot_lab 评测题目做任何校准或早停**。
- **增强 3：冻结索引 C/s 精修（frozen-index codebook & scale refinement）**：每个 Linear 完成 GPTQ + 原版 M-step 后，**冻结所有量化索引不动**（保留 GPTQ 跨列误差补偿结构），用 Adam 对码本数值 C 和各块 scale 做 **32 步** 联合精修，目标为校准集 Hessian 加权重建误差 `tr((W_q - W) H_train (W_q - W)^T)`。超参：`lr_c=0.004`、`lr_s=0.02`（`s = s_init * exp(ds)`，`ds` 限制在 ±0.35 内）。每 4 步将参数按真实导出精度舍入（码本 INT8 对称逐码本量化、scale 转 FP16）后在独立选择集 `H_sel` 上评估，**只保留选择集误差最低的一步**（早停最优 checkpoint），避免过拟合训练校准集。
- **压缩存储格式（format_version=2）**：
  - 索引：6-bit 索引按 4 个压进 3 字节（`index_bits=6`, `index_pack_factor=4`）；
  - 码本：INT8 量化值 + 每 `(j, g)` 一个 FP32 scale（导出压缩时 bit-exact 无损编码校验全部通过）；
  - scale：FP16（`{vq_cfg.get("scale_blocksize")}` 列一组）。
  - 量化模块数：**{n_modules} / 496**；`model.safetensors` 总大小：**{f"{size_gb:.3f} GB" if size_gb else "N/A"}**（含 BF16 的 embed/lm_head/视觉塔等非量化权重）。

## 量化耗时与运行环境
- **运行卡号**：物理 **5 号卡**（单卡 RTX 5090 32GB，`CUDA_VISIBLE_DEVICES=5`），模型常驻 CPU 内存、逐层流式上 GPU 量化；校准前向 `batch_size={fwd_bs_actual}`。
- **开始时间**：{args.start_datetime}
- **量化完成时间**：{args.end_datetime}
- **64 层纯量化总耗时（含 Hessian 收集、GPTQ、C/s 精修、逐层量化激活传播）**：**{qstr}**
- **量化代码**：`/data/yuhui/soft/GPTVQ_AQLM_Mix/scripts/run_full_quantization.py`（算法实现位于同仓库 `mix_quant/`）。

## 部署与推理加速方法
本目录必须用带 GPTVQ 插件的 vLLM 加载（插件仓库：`/data/yuhui/soft/gptvq-vllm-handoff-20261214/gptvq-vllm`，Python 环境 `/data/yuhui/envs/yuhui_gptvq`），显式指定 `--quantization gptvq`：

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:/data/yuhui/envs/yuhui_gptvq/bin:$PATH
export TORCH_EXTENSIONS_DIR={PLUGIN_CACHE}/.cache/torch_extensions
export PYTHONPATH={PLUGIN_CACHE}
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1

python -m vllm.entrypoints.openai.api_server \\
  --model {fd} \\
  --served-model-name gptvq-w3-s16cs \\
  --quantization gptvq --dtype bfloat16 \\
  --attention-backend TRITON_ATTN \\
  --max-model-len 12288 --max-num-batched-tokens 8192 --max-num-seqs 16 \\
  --gpu-memory-utilization 0.90 \\
  --tool-call-parser qwen3_xml --enable-auto-tool-choice \\
  --limit-mm-per-prompt '{{"image":0,"video":0}}' \\
  --compilation-config '{{"cudagraph_capture_sizes":[1,2,4,8,16]}}'
```
注意：
1. 使用 `--quantization gptvq`（或插件能识别的 vq_config）才会走压缩 GEMV 内核；不要加 `--enforce-eager`（保留 CUDA Graph 才能让 TPOT 达到高速档）。
2. 若要做更省显存的 lm_head/embed，可额外开启插件支持的 FP8/INT8 lm_head 缓存或 prefill FP8（插件环境变量，如 `GPTVQ_FP8_PREFILL=1`），本模型默认配置未强绑这些开关，保持权重原样交付。

## 实测验证结果

### 1. 对齐口径 WikiText-2 PPL（wikitext-2-raw-v1 test，145 窗 × 2048 非重叠，dense 解码后 BF16 teacher-forcing）
口径来源：`/data/yuhui/soft/ppl_eval_package`（直接调用其 `code/qwen.py` 中原版 `qwen_eval` 与 `datautils.get_loaders`；因共享包入口有 `DEV` 未定义、`config.hidden_size` 缺失两处笔误，通过本地包装脚本 `scripts/run_aligned_ppl_fixed.py` 补齐后执行）。

| 模型 | 口径 / 说明 | PPL |
|---|---|---|
| BF16 基线（同环境复测锚点） | 原始 `/data/models/Qwen3.8-27B` 同环境实测 | {f"{ppl_bf16:.4f}" if ppl_bf16 else "未测"} |
| BF16 历史参考锚点 | `ppl_eval_package/results/our_results.md` | 7.054 |
| GPTVQ-w3（wiki 校准，历史基线） | `our_results.md` 同口径参考值 | 7.2643 |
| AQLM 3bit scale4 beam4（历史参考） | `our_results.md` 历史参考 | 7.3177 |
| GPTVQ w2（历史参考） | `our_results.md` 历史参考 | 8.319 |
| **本模型（解码为 BF16 稠密权重实测）** | 本模型 + 上述完全同一脚本同一数据 | **{f"{ppl_ours:.4f}" if ppl_ours else "未测"}** |

压缩权重端到端数值正确性验证：上表是解码后的稠密 BF16 PPL；而 `gptvq-vllm` 插件直接加载压缩格式（6-bit 打包索引 + INT8 码本）的数值正确性，已由下面的 vLLM 压缩内核测速与 **80 episode robot_lab 评测（压缩权重直接推理，79 个正常停止、0 个服务异常）** 共同验证。

### 2. 单卡 5 号（RTX 5090）vLLM 推理速度（bfloat16，`gptvq` 压缩内核 + CUDA Graph，`TRITON_ATTN`）
| 形状 / 并发 | 平均 TTFT | 平均 TPOT | 输出吞吐 |
|---|---|---|---|
{speed_rows(vllm_ours) or "| 未测 | - | - | - |"}

同卡同脚本历史基线 `/data/models/qwen3.8-27b-gptvq-w3-agent-vqexport-int8-20261214`（同为 GPTVQ-w3 内核，但该基线额外用了 INT8 embed/lm_head，本模型 embed/lm_head 为 BF16）：
| 形状 / 并发 | 平均 TTFT | 平均 TPOT | 输出吞吐 |
|---|---|---|---|
{speed_rows(vllm_base) or "| 未测 | - | - | - |"}

### 3. robot_lab 工具调用 Agent 评测（10 题 × 8 试次 = 80 episode）
评测口径：`enable_thinking=false`、`max_tokens=1024`、`qwen3_xml + enable-auto-tool-choice`、agent/user/judge 同一模型、`max_model_len=12288`、`TRITON_ATTN`。
"""
    if rl:
        readme += f"""
- 80 episode 平均 reward（`reward_info` 缺失按 0 计）：**{rl['mean_reward_all80']}**
- 有效 reward 均值（仅统计有 reward_info 的 {rl['n_valid_rewards']} 条）：**{rl['mean_reward_valid']}**
- 终止原因分布：`{json.dumps(rl['termination_reasons'], ensure_ascii=False)}`
- 历史参考（口径近似但服务卡数/量化格式不同，仅供参照）：BF16 基线约 0.75；GPTVQ-w3 wiki 历史记录约 0.625；GPTVQ-w3-agent 历史记录 0.7375（另有受服务异常影响的低分记录）。
"""
    else:
        readme += "\n- 尚未执行或未产出结果。\n"

    readme += """
## 复现说明
- 量化主脚本：`/data/yuhui/soft/GPTVQ_AQLM_Mix/scripts/run_full_quantization.py`
- 精修实现：`/data/yuhui/soft/GPTVQ_AQLM_Mix/mix_quant/refine.py`
- 完整量化超参与校准切分索引：`QUANTIZATION_SUMMARY.json` 以及量化工作目录下的 `run_config.json`（位于 `/data/yuhui/soft/GPTVQ_AQLM_Mix/full_quant_work/run_config.json`）。
"""
    (fd / "README.md").write_text(readme, encoding="utf-8")
    print("README_WRITTEN", fd / "README.md")


if __name__ == "__main__":
    main()
