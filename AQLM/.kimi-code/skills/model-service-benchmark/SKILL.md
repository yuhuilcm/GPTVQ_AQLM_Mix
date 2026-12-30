---
name: model-service-benchmark
description: Start or reuse a vLLM OpenAI service for a local model and run the Dockerized performance benchmark with configurable GPUs, CUDA Graph, MTP, DFlash, DSpark, context length, concurrency, and output paths
type: prompt
whenToUse: When the user provides a local model path and wants vLLM service startup plus the standard Docker performance benchmark, with optional CUDA Graph, speculative decoding, tool calling, or service restart
disableModelInvocation: false
---

# vLLM 服务启动与 Docker 性能测试

用户请求：`$ARGUMENTS`

根据用户请求解析模型路径、GPU、服务名称、端口、CUDA Graph、MTP/DFlash/DSpark、dtype、上下文长度和 benchmark 范围。模型路径是必需项；不要假设当前对话中的旧模型仍是用户想测的模型。

## 默认参数

```text
Conda：yuhui_aqlm
GPU：0
服务名：模型目录 basename
端口：8322
监听：0.0.0.0
TP：GPU 数量
dtype：float16
max_model_len：8192
max_num_batched_tokens：8192
max_num_seqs：8
gpu_memory_utilization：0.90
CUDA Graph：开启
Graph 捕获：1,2,4,8
speculative decoding：关闭
工具调用：关闭
```

benchmark 默认：

```text
镜像：harbor.xffuture.com/llm-optimize-algo/benchmark:v1.0.1.11
NUMREPEATS：1
MAX_TOKENS：1000
CONCURRENCIES：1 4 8
LENGTHS：512 1024 2048 4096 8192 20000 40000 60000
输出根目录：/data/yuhui/workspace/tst_out
Transformers：5.20.2
PyPI：https://mirrors.ustc.edu.cn/pypi/simple
```

镜像内继续使用 `TOKENZIER_DIR` 这个历史拼写，不要擅自改成 `TOKENIZER_DIR`。

## 可选参数

通过环境变量传给脚本：

- `ENABLE_CUDA_GRAPH=0`：关闭 Graph，改用 eager；默认开启；
- `CAPTURE_SIZES=1,2,4,8,16,32`：修改 Graph 捕获范围；
- `MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`MAX_NUM_BATCHED_TOKENS`、`GPU_MEMORY_UTILIZATION`；
- `DTYPE=bfloat16`：需要 BF16 时使用；
- `TP_SIZE`：覆盖默认 TP；
- `ENABLE_TOOLS=1`：增加 `qwen3_coder` 工具解析和 `qwen3` 推理解析；
- `VLLM_EXTRA_ARGS`：其他明确要求的 vLLM 参数。

MTP、DFlash、DSpark 是互斥方法，不要同时开启。可以使用完整 JSON：

```bash
SPECULATIVE_CONFIG='{"method":"dflash","model":"/path/to/draft","num_speculative_tokens":7}'
```

或者分别设置：

```bash
SPECULATIVE_METHOD=mtp|dflash|dspark
DRAFT_MODEL=/path/to/draft
NUM_SPECULATIVE_TOKENS=7
```

非 MTP 方法必须提供 draft 路径。MTP 可以在目标 checkpoint 中已有适用权重时复用目标模型；若缺少 `mtp.*` 权重，不得假装 MTP 已生效。DFlash/DSpark 也必须核对实际 draft checkpoint。

当前 Qwen3.8 可参考的本地资源：

```text
MTP：/data/models/Qwen3.8-27B-Mix-SELF_ATTN_LINEAR-MLP-NVFP4-1010-MTP
DSpark：/data/models/Qwen3.8-27B-DSpark
DFlash2：/data/models/Qwen3.8-27B-DFlash2
```

## 执行流程

### 1. 检查模型、服务和资源

- 确认模型目录及 tokenizer/config 存在；
- 使用 `nvidia-smi` 检查用户指定 GPU；
- 检查端口和 `/v1/models`；
- 若端口上已经是同一个目标模型且配置满足要求，直接复用；
- 不终止无关服务或其他用户进程；
- 用户明确要求重启时，只停止对应服务。

如果用户要求模型标称最大上下文，但 vLLM 因 KV cache 拒绝启动，读取实际错误并报告可运行限制；不要静默降低长度、关闭 Graph 或取消 speculative 配置。

### 2. 启动服务

创建输出目录：

```bash
mkdir -p /data/yuhui/workspace/tst_out/tst_out_<模型basename>
```

后台启动，设置 `disable_timeout=true`：

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_service.sh \
  <模型路径> <GPU列表> <服务名称> <端口> \
  > /data/yuhui/workspace/tst_out/tst_out_<模型basename>/service.log 2>&1
```

例如可选参数应放在命令前：

```bash
ENABLE_CUDA_GRAPH=1 MAX_MODEL_LEN=8192 \
bash ${KIMI_SKILL_DIR}/scripts/run_service.sh \
  /path/to/model 0,1 my-model 8322
```

### 3. 验证服务

轮询：

```bash
curl --fail http://127.0.0.1:<端口>/v1/models
```

确认返回的 `id` 等于用户要求的服务名。然后做一次短中文生成，不能仅凭端口监听就宣称推理正常。若启动失败，读取服务日志并修复本次相关原因。

### 4. 启动 Docker benchmark

服务验证后使用后台任务：

```bash
bash ${KIMI_SKILL_DIR}/scripts/run_benchmark.sh \
  <模型路径> <服务名称> <端口> \
  > /data/yuhui/workspace/tst_out/tst_out_<模型basename>_driver.log 2>&1
```

默认测试输出位于：

```text
/data/yuhui/workspace/tst_out/tst_out_<模型basename>/
```

Docker 使用 `--network=host`，不使用 `-it`，以便后台运行。失败或中断时只清理同名 benchmark 容器；服务默认继续运行。

如镜像已内置兼容的 Transformers，可设置 `INSTALL_TRANSFORMERS=0`。否则默认通过中科大镜像安装 5.20.2。自定义镜像使用 `BENCHMARK_IMAGE`。

### 5. 汇报结果

最终直接给用户表格，不要只给日志路径。至少包括：

- 输入长度、并发、输出吞吐 token/s；
- 请求吞吐、平均请求耗时、TTFT；
- 如脚本支持，补充 TPOT、显存、GPU 利用率和功耗；
- 相对基线的提升；
- 失败配置及具体原因；
- 最佳配置及其完整启动命令。

明确区分总吞吐和单请求吞吐，不把预热或启动编译时间混入稳态结论。服务默认保持运行，并在最后汇报服务名称、端口、访问地址和实际任务状态。

## 当前参考实现

```text
${KIMI_SKILL_DIR}/scripts/run_service.sh
${KIMI_SKILL_DIR}/scripts/run_benchmark.sh
```

默认不执行量化、PPL、HF 导出，不删除模型或旧结果。所有未实际运行的项目必须明确标为未测试。
