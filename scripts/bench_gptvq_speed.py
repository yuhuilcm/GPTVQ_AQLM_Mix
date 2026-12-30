import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--calibration", default="/data/yuhui/dataset/calibration/qwen3_8_n128_s2048.pt")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--input-lens", default="1024,2048")
    p.add_argument("--concurrencies", default="1,4,8")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--capture-sizes", default="1,2,4,8,16")
    p.add_argument("--attention-backend", default="TRITON_ATTN")
    p.add_argument("--ppl-data", default="/data/yuhui/workspace/gptvq_int8/wikitext2_test_raw.txt")
    p.add_argument("--ppl-max-blocks", type=int, default=145)
    p.add_argument("--skip-ppl", action="store_true")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    calib = torch.load(args.calibration, map_location="cpu", weights_only=True)
    comp_cfg = {"cudagraph_capture_sizes": [int(x) for x in args.capture_sizes.split(",")]}
    kwargs = {}
    if args.attention_backend:
        kwargs["attention_config"] = {"backend": args.attention_backend}

    t0 = time.time()
    llm = LLM(
        model=args.model,
        quantization="gptvq",
        dtype=args.dtype,
        enforce_eager=False,
        compilation_config=comp_cfg,
        max_model_len=4096,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=False,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        **kwargs,
    )
    load_s = time.time() - t0
    sampling = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True)

    input_lens = [int(x) for x in args.input_lens.split(",")]
    concurrencies = [int(x) for x in args.concurrencies.split(",")]

    payload = {
        "config": {"model": args.model, "dtype": args.dtype, "quantization": "gptvq", "load_seconds": load_s,
                   "input_lens": input_lens, "concurrencies": concurrencies, "repeats": args.repeats},
        "results": [],
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for ilen in input_lens:
        for conc in concurrencies:
            runs = []
            for r in range(args.repeats + 1):
                prompts = [
                    TokensPrompt(prompt_token_ids=calib[(r * conc + i) % calib.shape[0], :ilen].tolist())
                    for i in range(conc)
                ]
                t_start = time.perf_counter()
                outs = llm.generate(prompts, sampling, use_tqdm=False)
                wall = time.perf_counter() - t_start
                ttfts = [o.metrics.first_token_latency for o in outs]
                tpots = [
                    (o.metrics.last_token_ts - o.metrics.first_token_ts) / (args.max_tokens - 1)
                    for o in outs
                ]
                rec = {
                    "repeat": r - 1,
                    "wall_s": wall,
                    "output_tok_s": conc * args.max_tokens / wall,
                    "ttft_ms": statistics.mean(ttfts) * 1000,
                    "tpot_ms": statistics.mean(tpots) * 1000,
                }
                if r > 0:
                    runs.append(rec)
            mean_wall = statistics.mean(x["wall_s"] for x in runs)
            mean_ttft = statistics.mean(x["ttft_ms"] for x in runs)
            mean_tpot = statistics.mean(x["tpot_ms"] for x in runs)
            summary = {
                "input_len": ilen,
                "concurrency": conc,
                "wall_s_mean": mean_wall,
                "output_tok_s": conc * args.max_tokens / mean_wall,
                "ttft_ms": mean_ttft,
                "tpot_ms": mean_tpot,
                "pure_decode_tok_s": 1000.0 / mean_tpot,
                "runs": runs,
            }
            payload["results"].append(summary)
            print(f"i{ilen} c{conc}: out={summary['output_tok_s']:.2f} tok/s TTFT={mean_ttft:.2f}ms TPOT={mean_tpot:.3f}ms", flush=True)
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    if not args.skip_ppl:
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            text = Path(args.ppl_data).read_text()
            token_ids = tokenizer.encode(text, add_special_tokens=True)
            bs = 2048
            blocks = []
            for start in range(0, len(token_ids) - bs, bs):
                b = token_ids[start:start + bs]
                if len(b) == bs:
                    blocks.append(b)
            blocks = blocks[:args.ppl_max_blocks]
            ppl_sampling = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
            outputs = llm.generate([TokensPrompt(prompt_token_ids=b) for b in blocks], ppl_sampling, use_tqdm=True)
            nll = 0.0
            count = 0
            for ids, output in zip(blocks, outputs):
                logprobs = output.prompt_logprobs
                for token_id, position in zip(ids[1:], logprobs[1:]):
                    nll -= position[token_id].logprob
                    count += 1
            ppl = math.exp(nll / count)
            payload["vllm_packed_prompt_logprob_ppl"] = {"ppl": ppl, "tokens": count, "blocks": len(blocks)}
            print(f"VLLM_PACKED_PPL={ppl:.4f} (tokens={count}, blocks={len(blocks)})", flush=True)
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        except Exception as e:
            print(f"vLLM packed PPL skipped due to error: {e}", flush=True)


if __name__ == "__main__":
    main()
