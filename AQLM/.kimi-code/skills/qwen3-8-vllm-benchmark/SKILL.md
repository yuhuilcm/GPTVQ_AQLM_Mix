---
name: qwen3-8-vllm-benchmark
description: Benchmark Qwen3.8-27B AQLM vLLM throughput and latency on fixed 2048-token inputs and 128-token outputs at concurrency 1, 4, and 8, comparing eager, CUDA Graph, and tuned CUDA Graph configurations
type: prompt
whenToUse: When the user asks to benchmark Qwen3.8 AQLM vLLM inference, measure throughput, TTFT, TPOT, GPU memory/utilization/power, compare CUDA Graph against eager mode, or tune vLLM concurrency performance
disableModelInvocation: false
arguments:
  - mode
---

# Qwen3.8-27B AQLM vLLM 性能测试

请求模式：`$mode`

如果用户未指定模式，明确要求 CUDA Graph 调优时使用 `tuned`，要求完整对照实验时使用 `all`，只汇总已有结果时使用 `compare`。不要仅因用户询问性能数据就自动重新运行测试；已有结果可先读取。

## 固定环境与模型

- Conda 环境：`yuhui_aqlm`
- Python：`/data/miniforge3/envs/yuhui_aqlm/bin/python`
- 模型：`/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/medium_hf_output`
- 固定长度输入：`/data/yuhui/dataset/calibration/qwen3_8_n128_s2048.pt`
- 默认物理 GPU：0
- AQLM 目录：`/data/yuhui/soft/AQLM`
- 结果目录：`/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/logs`

只能使用上述 Conda 环境。除非用户明确指定，否则不要使用其他 GPU。

启动前检查 `nvidia-smi` 和 8321 服务。若 GPU 0 已被服务或其他任务占用，不要终止它们，也不要假装测试完成；报告资源冲突。只有用户明确允许停止服务或更换 GPU 时才改变资源分配。

本 Skill 不负责启动或关闭模型服务。

## 固定测试协议

所有模式均使用：

- 每请求输入：2048 token；
- 每请求输出：128 token；
- 并发：1、4、8；
- 每个并发预热 1 轮，正式测量 3 轮；
- FP16、贪心生成、`ignore_eos=True`；
- 关闭 prefix cache；
- `max_model_len=2304`；
- `gpu_memory_utilization=0.85`。

记录：

- 请求吞吐 req/s；
- 输出 token/s；
- 输入 token/s 和输入+输出总 token/s；
- 批量端到端耗时；
- TTFT 均值、P50、P95；
- TPOT 均值、P50、P95；
- 排队、prefill、decode 时间；
- GPU 最大显存、平均利用率、平均功耗；
- prefix cache 命中数、抢占数和损坏输出。

预热不计入正式结果。完整模式应有 3 轮预热、9 轮正式测量、39 个正式请求和 4992 个正式输出 token。

## 测试模式

### eager

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_benchmark.sh eager
```

使用 `enforce_eager=True`，禁用 CUDA Graph。结果：

```text
vllm_throughput.json
vllm_throughput.log
```

### 普通 CUDA Graph

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_benchmark.sh graph
```

Graph 捕获尺寸为 `[1,2,4,8]`，`max_num_batched_tokens=4096`，`max_num_seqs=8`。结果：

```text
vllm_throughput_cudagraph.json
vllm_throughput_cudagraph.log
```

### 调优 CUDA Graph

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_benchmark.sh tuned
```

Graph 捕获尺寸为 `[1,2,4,8,16,32]`，`max_num_batched_tokens=8192`，`max_num_seqs=32`。结果：

```text
vllm_throughput_cudagraph_tuned.json
vllm_throughput_cudagraph_tuned.log
```

### 完整三组对照

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_benchmark.sh all
```

依次运行 eager、graph、tuned，然后汇总。不要在 GPU 忙碌时启动。长任务使用后台 Bash，并设置 `disable_timeout=true`。

### 只汇总已有结果

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_benchmark.sh compare
```

不运行模型、不占用 GPU。输出：

```text
/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/logs/vllm_throughput_comparison.json
```

## 结果检查与汇报

完成后必须读取实际 JSON，不要只根据日志末尾推断成功。确认：

- 每个输出恰好 128 token；
- 正式测量轮数完整；
- `cached_tokens=0`；
- `preemptions=0`；
- 无损坏输出、Traceback、RuntimeError 或 CUDA OOM。

汇报各并发的输出 token/s、req/s、批量耗时、TTFT、TPOT、显存、利用率和功耗。计算相对 eager 的吞吐提升，并说明延迟变化。

注意：非 eager 配置同时启用了 vLLM 编译和 CUDA Graph，因此对比结果是完整配置的差别，不是单独隔离 CUDA Graph 的收益。

默认不做 PPL、精度测试、HF 导出或服务管理。保留所有历史 JSON 和日志，不删除不明文件。
