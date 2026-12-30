import json
from pathlib import Path

LOG_DIR = Path("/data/yuhui/soft/AQLM/experiments/qwen3_8_medium/logs")
FILES = {
    "eager": "vllm_throughput.json",
    "graph": "vllm_throughput_cudagraph.json",
    "tuned": "vllm_throughput_cudagraph_tuned.json",
}


def main():
    results = {}
    missing = []
    for name, filename in FILES.items():
        path = LOG_DIR / filename
        if path.exists():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            missing.append(str(path))
    if not results:
        raise SystemExit("No benchmark results found: " + ", ".join(missing))

    comparison = {}
    for concurrency in ("1", "4", "8"):
        comparison[concurrency] = {}
        print(f"\nConcurrency {concurrency}")
        print(
            "config  output_tok/s  wall_s  TTFT_s  TPOT_ms  "
            "memory_MiB  power_W"
        )
        for name, data in results.items():
            summary = data["summary"].get(concurrency)
            if summary is None:
                continue
            row = {
                "output_tokens_per_second": summary["output_tokens_per_second"]["mean"],
                "wall_seconds": summary["wall_seconds"]["mean"],
                "ttft_seconds": summary["ttft_seconds"]["mean"],
                "tpot_ms": summary["tpot_seconds"]["mean"] * 1000,
                "memory_mib": summary["gpu_memory_mib_max"],
                "power_watts": summary["gpu_power_watts_mean"],
            }
            comparison[concurrency][name] = row
            print(
                f"{name:7} {row['output_tokens_per_second']:12.3f} "
                f"{row['wall_seconds']:7.3f} {row['ttft_seconds']:7.3f} "
                f"{row['tpot_ms']:8.2f} {row['memory_mib']:11.0f} "
                f"{row['power_watts']:8.1f}"
            )

    output = LOG_DIR / "vllm_throughput_comparison.json"
    output.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to {output}")
    if missing:
        print("Missing configurations: " + ", ".join(missing))


if __name__ == "__main__":
    main()
