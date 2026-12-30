"""wikitext-2 PPL 测试 (vLLM 离线, prompt_logprobs 求输入 NLL)。

用法:
  CUDA_VISIBLE_DEVICES=0 python compute_ppl_vllm.py \
      /data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed \
      [--seqlen 2048] [--dtype bfloat16] [--output ppl.json]

数据: /data/yuhui/dataset/wikitext-2-v1/wikitext-2-v1-test.parquet (page 列)
口径: 全部测试文本拼接后按 seqlen=2048 切块 (丢弃尾部不足一块的部分),
      每块取 prompt_logprobs, NLL = -sum(logp(token_i | token_<i)),
      PPL = exp(NLL 总和 / 预测 token 总数)。
"""
import argparse
import json
import math
import time

import pyarrow.parquet as pq
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--pp", type=int, default=1,
                        help="pipeline_parallel_size (BF16 原模型用 2)")
    parser.add_argument("--gpu-mem-util", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=32,
                        help="PPL 逐块串行推理，无需默认 256，降低以适配 Mamba 缓存块数")
    parser.add_argument("--dataset",
                        default="/data/yuhui/dataset/wikitext-2-v1/wikitext-2-v1-test.parquet")
    parser.add_argument("--output", default="")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="禁用 CUDA Graph (PPL 纯 prefill 场景省显存)")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    table = pq.read_table(args.dataset)
    text = "\n\n".join(table.column("page").to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    token_ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n_blocks = token_ids.numel() // args.seqlen
    token_ids = token_ids[:n_blocks * args.seqlen]
    print(f"total tokens used: {token_ids.numel()} ({n_blocks} blocks x {args.seqlen})",
          flush=True)

    llm = LLM(model=args.model, dtype=args.dtype,
              pipeline_parallel_size=args.pp,
              max_model_len=args.seqlen + 8,
              gpu_memory_utilization=args.gpu_mem_util,
              max_num_seqs=args.max_num_seqs,
              enforce_eager=args.enforce_eager,
              compilation_config=None if args.enforce_eager else
              {"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32]},
              enable_prefix_caching=False,
              language_model_only=True,
              trust_remote_code=True)
    sampling = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)

    nll_sum = 0.0
    n_tokens = 0
    start = time.time()
    for i in range(n_blocks):
        block = token_ids[i * args.seqlen:(i + 1) * args.seqlen].tolist()
        outputs = llm.generate(TokensPrompt(prompt_token_ids=block), sampling,
                               use_tqdm=False)
        logprobs = outputs[0].prompt_logprobs
        assert len(logprobs) == len(block)
        for pos, entry in enumerate(logprobs):
            if pos == 0 or entry is None:
                continue
            # entry: {token_id: Logprob(logprob=..., rank=..., decoded_token=...)}
            token_logp = entry[block[pos]].logprob
            nll_sum -= token_logp
            n_tokens += 1
        if (i + 1) % 10 == 0 or i + 1 == n_blocks:
            elapsed = time.time() - start
            print(f"[{i + 1}/{n_blocks}] running PPL={math.exp(nll_sum / n_tokens):.4f} "
                  f"({n_tokens} tokens, {elapsed:.0f}s)", flush=True)

    ppl = math.exp(nll_sum / n_tokens)
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "seqlen": args.seqlen,
        "nll_sum": nll_sum,
        "num_predicted_tokens": n_tokens,
        "ppl": ppl,
        "wall_seconds": time.time() - start,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
