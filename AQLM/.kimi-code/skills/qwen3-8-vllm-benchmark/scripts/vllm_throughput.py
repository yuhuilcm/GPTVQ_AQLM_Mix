import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch


def percentile(values, quantile):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def summarize(values):
    return {
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
    }


def gpu_sample():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    memory_mib, utilization_percent, power_watts = result.stdout.strip().split(",")
    return {
        "timestamp": time.time(),
        "memory_mib": float(memory_mib.strip()),
        "utilization_percent": float(utilization_percent.strip()),
        "power_watts": float(power_watts.strip()),
    }


def gpu_summary(samples, start, end):
    selected = [sample for sample in samples if start <= sample["timestamp"] <= end]
    if not selected:
        return {"sample_count": 0}
    return {
        "sample_count": len(selected),
        "memory_mib_max": max(sample["memory_mib"] for sample in selected),
        "utilization_percent_mean": statistics.mean(
            sample["utilization_percent"] for sample in selected
        ),
        "power_watts_mean": statistics.mean(sample["power_watts"] for sample in selected),
        "power_watts_max": max(sample["power_watts"] for sample in selected),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/medium_hf_output",
    )
    parser.add_argument(
        "--calibration",
        default="/data/yuhui/dataset/calibration/qwen3_8_n128_s2048.pt",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--capture-sizes", default="1,2,4,8")
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument(
        "--output",
        default="/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/logs/vllm_throughput.json",
    )
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    calibration = torch.load(args.calibration, map_location="cpu", weights_only=True)
    assert calibration.shape[1] == 2048
    assert calibration.shape[0] >= 8
    token_rows = [row.tolist() for row in calibration]
    capture_sizes = [int(value) for value in args.capture_sizes.split(",")]
    compilation_config = (
        {"cudagraph_capture_sizes": capture_sizes} if args.cuda_graph else None
    )

    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=not args.cuda_graph,
        compilation_config=compilation_config,
        max_model_len=2304,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        disable_log_stats=False,
        language_model_only=True,
        trust_remote_code=True,
    )
    sampling = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)

    gpu_samples = []
    stop_polling = threading.Event()

    def poll_gpu():
        while not stop_polling.is_set():
            try:
                gpu_samples.append(gpu_sample())
            except Exception as error:
                print(f"GPU sampling warning: {error}", flush=True)
            stop_polling.wait(0.5)

    polling_thread = threading.Thread(target=poll_gpu, daemon=True)
    polling_thread.start()

    payload = {
        "model": args.model,
        "configuration": {
            "input_tokens_per_request": 2048,
            "output_tokens_per_request": 128,
            "concurrencies": [1, 4, 8],
            "warmup_batches_per_concurrency": 1,
            "measured_batches_per_concurrency": args.repeats,
            "dtype": "float16",
            "enforce_eager": not args.cuda_graph,
            "cuda_graph_capture_sizes": capture_sizes if args.cuda_graph else [],
            "prefix_caching": False,
            "max_model_len": 2304,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "max_num_seqs": args.max_num_seqs,
            "gpu_memory_utilization": 0.85,
            "sampling": "greedy, ignore_eos=True",
        },
        "warmups": [],
        "runs": [],
        "summary": {},
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def run_batch(concurrency, repeat, warmup, batch_index):
        prompts = [
            TokensPrompt(prompt_token_ids=token_rows[(batch_index * 8 + index) % len(token_rows)])
            for index in range(concurrency)
        ]
        start_wall = time.time()
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        wall_seconds = time.perf_counter() - start
        end_wall = time.time()

        request_metrics = []
        for output in outputs:
            assert len(output.prompt_token_ids) == 2048
            completion = output.outputs[0]
            generated_tokens = len(completion.token_ids)
            assert generated_tokens == 128, generated_tokens
            assert completion.finish_reason == "length", completion.finish_reason
            metrics = output.metrics
            assert metrics is not None
            assert not metrics.is_corrupted
            queue_seconds = max(0.0, metrics.scheduled_ts - metrics.queued_ts)
            prefill_seconds = max(0.0, metrics.first_token_ts - metrics.scheduled_ts)
            decode_seconds = max(0.0, metrics.last_token_ts - metrics.first_token_ts)
            request_metrics.append(
                {
                    "request_id": output.request_id,
                    "ttft_seconds": metrics.first_token_latency,
                    "queue_seconds": queue_seconds,
                    "prefill_seconds": prefill_seconds,
                    "decode_seconds": decode_seconds,
                    "tpot_seconds": decode_seconds / (generated_tokens - 1),
                    "num_preemptions": metrics.num_preemptions,
                    "num_cached_tokens": output.num_cached_tokens or 0,
                }
            )

        input_tokens = concurrency * 2048
        output_tokens = concurrency * 128
        return {
            "concurrency": concurrency,
            "repeat": repeat,
            "warmup": warmup,
            "wall_seconds": wall_seconds,
            "requests_per_second": concurrency / wall_seconds,
            "output_tokens_per_second": output_tokens / wall_seconds,
            "input_tokens_per_second": input_tokens / wall_seconds,
            "total_tokens_per_second": (input_tokens + output_tokens) / wall_seconds,
            "ttft_seconds": summarize(
                [item["ttft_seconds"] for item in request_metrics]
            ),
            "tpot_seconds": summarize([item["tpot_seconds"] for item in request_metrics]),
            "queue_seconds": summarize([item["queue_seconds"] for item in request_metrics]),
            "prefill_seconds": summarize(
                [item["prefill_seconds"] for item in request_metrics]
            ),
            "decode_seconds": summarize([item["decode_seconds"] for item in request_metrics]),
            "preemptions": sum(item["num_preemptions"] for item in request_metrics),
            "cached_tokens": sum(item["num_cached_tokens"] for item in request_metrics),
            "gpu": gpu_summary(gpu_samples, start_wall, end_wall),
            "requests": request_metrics,
        }

    batch_index = 0
    try:
        for concurrency in (1, 4, 8):
            warmup = run_batch(concurrency, 0, True, batch_index)
            payload["warmups"].append(warmup)
            batch_index += 1
            print(
                f"Warmup concurrency={concurrency}: {warmup['wall_seconds']:.3f}s",
                flush=True,
            )
            save()
            for repeat in range(1, args.repeats + 1):
                result = run_batch(concurrency, repeat, False, batch_index)
                payload["runs"].append(result)
                batch_index += 1
                print(
                    f"concurrency={concurrency} repeat={repeat} "
                    f"wall={result['wall_seconds']:.3f}s "
                    f"output={result['output_tokens_per_second']:.3f} tok/s "
                    f"requests={result['requests_per_second']:.3f} req/s "
                    f"TTFT={result['ttft_seconds']['mean']:.3f}s "
                    f"TPOT={result['tpot_seconds']['mean'] * 1000:.2f}ms",
                    flush=True,
                )
                save()

        for concurrency in (1, 4, 8):
            runs = [run for run in payload["runs"] if run["concurrency"] == concurrency]
            requests = [request for run in runs for request in run["requests"]]
            gpu_runs = [run["gpu"] for run in runs if run["gpu"]["sample_count"] > 0]
            payload["summary"][str(concurrency)] = {
                "wall_seconds": summarize([run["wall_seconds"] for run in runs]),
                "requests_per_second": summarize(
                    [run["requests_per_second"] for run in runs]
                ),
                "output_tokens_per_second": summarize(
                    [run["output_tokens_per_second"] for run in runs]
                ),
                "input_tokens_per_second": summarize(
                    [run["input_tokens_per_second"] for run in runs]
                ),
                "total_tokens_per_second": summarize(
                    [run["total_tokens_per_second"] for run in runs]
                ),
                "ttft_seconds": summarize(
                    [request["ttft_seconds"] for request in requests]
                ),
                "tpot_seconds": summarize([request["tpot_seconds"] for request in requests]),
                "queue_seconds": summarize([request["queue_seconds"] for request in requests]),
                "prefill_seconds": summarize(
                    [request["prefill_seconds"] for request in requests]
                ),
                "decode_seconds": summarize(
                    [request["decode_seconds"] for request in requests]
                ),
                "preemptions": sum(run["preemptions"] for run in runs),
                "cached_tokens": sum(run["cached_tokens"] for run in runs),
                "gpu_memory_mib_max": max(
                    run["memory_mib_max"] for run in gpu_runs
                ),
                "gpu_utilization_percent_mean": statistics.mean(
                    run["utilization_percent_mean"] for run in gpu_runs
                ),
                "gpu_power_watts_mean": statistics.mean(
                    run["power_watts_mean"] for run in gpu_runs
                ),
            }
        save()
        print(f"Saved benchmark results to {output_path}", flush=True)
    finally:
        stop_polling.set()
        polling_thread.join(timeout=5)


if __name__ == "__main__":
    main()
