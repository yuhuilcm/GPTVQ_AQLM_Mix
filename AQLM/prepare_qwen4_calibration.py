import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    parser.add_argument(
        "--parquet-path",
        type=Path,
        default=Path("/data/yuhui/dataset/wikitext-2-v1/wikitext-2-v1-train.parquet"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path), trust_remote_code=True, local_files_only=True
    )
    table = pq.read_table(args.parquet_path)
    col = "text" if "text" in table.column_names else "page"
    texts = [v for v in table.column(col).to_pylist() if isinstance(v, str) and v.strip()]
    joined = "\n\n".join(texts)
    enc = tokenizer(joined, return_tensors="pt", add_special_tokens=False)["input_ids"].squeeze(0)
    total_tokens = enc.numel()
    assert total_tokens > args.n * args.seqlen, f"Not enough tokens: {total_tokens}"

    rng = random.Random(args.seed)
    windows = []
    for _ in range(args.n):
        start = rng.randint(0, total_tokens - args.seqlen - 1)
        windows.append(enc[start : start + args.seqlen])
    data = torch.stack(windows).to(torch.int64)
    assert data.shape == (args.n, args.seqlen)
    assert int(data.min()) >= 0 and int(data.max()) < 248320

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
    digest = sha256_file(args.output)
    meta = {
        "source": str(args.parquet_path) + " (wikitext-2 train)",
        "tokenizer": str(args.model_path) + " (Qwen4 native tiktoken tokenizer, add_special_tokens=False)",
        "join": "\\n\\n",
        "seed": args.seed,
        "slicing": f"random.Random({args.seed}).randint(0, total-seqlen-1), contiguous {args.seqlen}-token windows",
        "shape": [args.n, args.seqlen],
        "dtype": "torch.int64",
        "total_train_tokens": int(total_tokens),
        "token_min": int(data.min()),
        "token_max": int(data.max()),
        "sha256": digest,
    }
    args.output.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Saved calibration tensor to {args.output}, sha256={digest}, tokens=[{meta['token_min']}, {meta['token_max']}]")


if __name__ == "__main__":
    main()
