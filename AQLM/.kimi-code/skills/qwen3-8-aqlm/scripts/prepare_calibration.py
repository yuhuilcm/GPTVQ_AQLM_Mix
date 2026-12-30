import argparse
import csv
import gzip
import hashlib
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

SEQUENCE_LENGTH = 2048
QUOTAS = {
    "chinese_general": 40,
    "english_general": 32,
    "python_code": 24,
    "math_reasoning": 16,
    "instruction_zh": 16,
}
RAW_FILES = {
    "chinese_general": (
        "raw/chinese_c4/chinese-c4-0000-of-0096.jsonl.zst",
        "cb66910197b2b571e3577edfb8a6d14dcb90354da96a4dc1a34d94c4293a5ec9",
    ),
    "english_general": (
        "raw/english_c4/c4-train.00000-of-01024.json.gz",
        "8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9",
    ),
    "python_code": (
        "raw/python_code/data.json",
        "9c40af895077d72688e050ef9dac823f729fd7c3bc6240d615e6d88e24054d12",
    ),
    "math_reasoning": (
        "raw/math/default_train.jsonl",
        "134364d59ef5d4a00e1f4269a3e4db0274d0b46e9f932bb6a6ea9b1790f748a5",
    ),
    "instruction_zh": (
        "raw/instruction_zh/train.csv",
        "8383d6dacfd4f03a99b29ecf0e18a21b13fc46e46acf57a7436d1562fb144a0d",
    ),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_hash(text):
    return hashlib.sha256("".join(text.split()).encode("utf-8")).hexdigest()


def clean_text(text):
    if not isinstance(text, str):
        return ""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()


def iter_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_gzip_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_zstd_jsonl(path):
    with subprocess.Popen(
        ["zstd", "-dc", str(path)],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    ) as process:
        for line in process.stdout:
            if line.strip():
                yield json.loads(line)
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"zstd failed for {path} with exit code {return_code}")


def sample_long_documents(
    records,
    source,
    quota,
    tokenizer,
    seed,
    stride,
    min_chars,
    max_chars,
    text_getter,
    locator_getter,
    seen_hashes,
    extra_filter=None,
):
    rng = random.Random(seed)
    offset = rng.randrange(stride)
    sequences = []
    metadata = []
    stats = Counter()
    for record_index, record in enumerate(records):
        stats["records_scanned"] += 1
        if len(sequences) >= quota or record_index % stride != offset:
            continue
        stats["stride_candidates"] += 1
        text = clean_text(text_getter(record))
        if not min_chars <= len(text) <= max_chars:
            stats["invalid_character_length"] += 1
            continue
        if extra_filter is not None and not extra_filter(record, text):
            stats["failed_source_filter"] += 1
            continue
        text_hash = normalized_hash(text)
        if text_hash in seen_hashes:
            stats["duplicate_text"] += 1
            continue
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        stats["documents_tokenized"] += 1
        if len(token_ids) < SEQUENCE_LENGTH:
            stats["insufficient_tokens"] += 1
            continue
        crop_start = rng.randint(0, len(token_ids) - SEQUENCE_LENGTH)
        sequence = token_ids[crop_start : crop_start + SEQUENCE_LENGTH]
        seen_hashes.add(text_hash)
        sequences.append(sequence)
        metadata.append(
            {
                "source": source,
                "record_index": record_index,
                "locator": locator_getter(record),
                "original_characters": len(text),
                "original_tokens": len(token_ids),
                "crop_start": crop_start,
                "crop_tokens": SEQUENCE_LENGTH,
                "normalized_text_sha256": text_hash,
            }
        )
        stats["selected"] += 1
    if len(sequences) != quota:
        raise RuntimeError(
            f"{source}: selected {len(sequences)} of {quota}; statistics={dict(stats)}"
        )
    return sequences, metadata, dict(stats)


def reservoir_sample(records, sample_size, seed):
    rng = random.Random(seed)
    reservoir = []
    records_scanned = 0
    for record_index, record in enumerate(records):
        records_scanned += 1
        if len(reservoir) < sample_size:
            reservoir.append((record_index, record))
            continue
        selected_index = rng.randrange(record_index + 1)
        if selected_index < sample_size:
            reservoir[selected_index] = (record_index, record)
    rng.shuffle(reservoir)
    return reservoir, records_scanned


def render_chat(tokenizer, question, answer):
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def pack_chat_records(
    records,
    source,
    quota,
    tokenizer,
    record_renderer,
    seen_hashes,
):
    sequences = []
    metadata = []
    stats = Counter()
    current_tokens = []
    current_record_indices = []
    for record_index, record in records:
        stats["records_examined"] += 1
        rendered = clean_text(record_renderer(record))
        if not rendered:
            stats["empty_rendered_text"] += 1
            continue
        text_hash = normalized_hash(rendered)
        if text_hash in seen_hashes:
            stats["duplicate_text"] += 1
            continue
        seen_hashes.add(text_hash)
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if not token_ids:
            stats["empty_token_sequence"] += 1
            continue
        current_tokens.extend(token_ids)
        current_record_indices.append(record_index)
        stats["records_packed"] += 1
        if len(current_tokens) < SEQUENCE_LENGTH:
            continue
        sequences.append(current_tokens[:SEQUENCE_LENGTH])
        metadata.append(
            {
                "source": source,
                "record_indices": current_record_indices,
                "format": "qwen_chat_template_packed_without_padding",
                "packed_tokens_before_trimming": len(current_tokens),
                "crop_start": 0,
                "crop_tokens": SEQUENCE_LENGTH,
            }
        )
        stats["selected"] += 1
        current_tokens = []
        current_record_indices = []
        if len(sequences) == quota:
            break
    if len(sequences) != quota:
        raise RuntimeError(
            f"{source}: selected {len(sequences)} of {quota}; statistics={dict(stats)}"
        )
    return sequences, metadata, dict(stats)


def chinese_filter(record, text):
    language = str(record.get("content_language", ""))
    cjk_characters = sum("\u4e00" <= char <= "\u9fff" for char in text)
    return "zho" in language and cjk_characters / len(text) >= 0.2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--model-path", type=Path, default=Path("/data/models/Qwen3.8-27B"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir or dataset_root / "calibration"
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = {}
    input_hashes = {}
    for source, (relative_path, expected_hash) in RAW_FILES.items():
        path = dataset_root / relative_path
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Input hash mismatch for {path}: {actual_hash}")
        input_files[source] = str(path)
        input_hashes[source] = actual_hash
        print(f"Verified input {source}: {path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
        use_fast=True,
    )
    if tokenizer.chat_template is None:
        raise ValueError("Qwen tokenizer has no chat template")

    all_sequences = []
    all_metadata = []
    source_statistics = {}
    seen_hashes = set()

    result = sample_long_documents(
        iter_zstd_jsonl(Path(input_files["chinese_general"])),
        "chinese_general",
        QUOTAS["chinese_general"],
        tokenizer,
        args.seed + 101,
        stride=61,
        min_chars=3000,
        max_chars=200000,
        text_getter=lambda record: record.get("text"),
        locator_getter=lambda record: {"url": record.get("url")},
        seen_hashes=seen_hashes,
        extra_filter=chinese_filter,
    )
    sequences, metadata, source_statistics["chinese_general"] = result
    all_sequences.extend(sequences)
    all_metadata.extend(metadata)
    print(f"Prepared chinese_general: {len(sequences)}")

    result = sample_long_documents(
        iter_gzip_jsonl(Path(input_files["english_general"])),
        "english_general",
        QUOTAS["english_general"],
        tokenizer,
        args.seed + 102,
        stride=127,
        min_chars=6000,
        max_chars=200000,
        text_getter=lambda record: record.get("text"),
        locator_getter=lambda record: {"url": record.get("url")},
        seen_hashes=seen_hashes,
    )
    sequences, metadata, source_statistics["english_general"] = result
    all_sequences.extend(sequences)
    all_metadata.extend(metadata)
    print(f"Prepared english_general: {len(sequences)}")

    result = sample_long_documents(
        iter_jsonl(Path(input_files["python_code"])),
        "python_code",
        QUOTAS["python_code"],
        tokenizer,
        args.seed + 103,
        stride=17,
        min_chars=6000,
        max_chars=200000,
        text_getter=lambda record: record.get("content"),
        locator_getter=lambda record: {
            "repository_name": record.get("repository_name"),
            "path": record.get("path"),
            "licenses": record.get("licenses"),
        },
        seen_hashes=seen_hashes,
        extra_filter=lambda record, text: record.get("lang") == "Python",
    )
    sequences, metadata, source_statistics["python_code"] = result
    all_sequences.extend(sequences)
    all_metadata.extend(metadata)
    print(f"Prepared python_code: {len(sequences)}")

    math_records, math_records_scanned = reservoir_sample(
        iter_jsonl(Path(input_files["math_reasoning"])),
        sample_size=768,
        seed=args.seed + 104,
    )
    result = pack_chat_records(
        math_records,
        "math_reasoning",
        QUOTAS["math_reasoning"],
        tokenizer,
        lambda record: render_chat(
            tokenizer,
            clean_text(record.get("question")),
            clean_text(record.get("answer")),
        ),
        seen_hashes,
    )
    sequences, metadata, math_stats = result
    math_stats["records_scanned"] = math_records_scanned
    math_stats["reservoir_size"] = len(math_records)
    source_statistics["math_reasoning"] = math_stats
    all_sequences.extend(sequences)
    all_metadata.extend(metadata)
    print(f"Prepared math_reasoning: {len(sequences)}")

    csv.field_size_limit(10_000_000)
    with Path(input_files["instruction_zh"]).open("r", encoding="utf-8", newline="") as handle:
        instruction_records, instruction_records_scanned = reservoir_sample(
            csv.DictReader(handle),
            sample_size=384,
            seed=args.seed + 105,
        )

    def render_instruction(record):
        instruction = clean_text(record.get("instruction"))
        input_text = clean_text(record.get("input"))
        output = clean_text(record.get("output"))
        question = instruction if not input_text else f"{instruction}\n\n{input_text}"
        return render_chat(tokenizer, question, output)

    result = pack_chat_records(
        instruction_records,
        "instruction_zh",
        QUOTAS["instruction_zh"],
        tokenizer,
        render_instruction,
        seen_hashes,
    )
    sequences, metadata, instruction_stats = result
    instruction_stats["records_scanned"] = instruction_records_scanned
    instruction_stats["reservoir_size"] = len(instruction_records)
    source_statistics["instruction_zh"] = instruction_stats
    all_sequences.extend(sequences)
    all_metadata.extend(metadata)
    print(f"Prepared instruction_zh: {len(sequences)}")

    if len(all_sequences) != 128 or len(all_metadata) != 128:
        raise AssertionError((len(all_sequences), len(all_metadata)))
    if any(len(sequence) != SEQUENCE_LENGTH for sequence in all_sequences):
        raise AssertionError("A sequence does not contain exactly 2048 tokens")

    combined = list(zip(all_sequences, all_metadata))
    random.Random(args.seed + 200).shuffle(combined)
    all_sequences, all_metadata = zip(*combined)
    calibration = torch.tensor(all_sequences, dtype=torch.int64, device="cpu")
    if calibration.shape != (128, SEQUENCE_LENGTH):
        raise AssertionError(calibration.shape)
    if calibration.min().item() < 0 or calibration.max().item() >= len(tokenizer):
        raise ValueError(
            f"Token ID range [{calibration.min().item()}, {calibration.max().item()}] "
            f"is invalid for tokenizer size {len(tokenizer)}"
        )
    unique_sequences = len({tuple(sequence) for sequence in all_sequences})
    if unique_sequences != 128:
        raise ValueError(f"Only {unique_sequences} unique token sequences")

    calibration_path = output_dir / "qwen3_8_n128_s2048.pt"
    metadata_path = output_dir / "qwen3_8_n128_s2048_metadata.json"
    validation_path = output_dir / "qwen3_8_n128_s2048_validation.json"
    torch.save(calibration, calibration_path)

    metadata_payload = {
        "model_path": str(args.model_path),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_length": len(tokenizer),
        "sequence_length": SEQUENCE_LENGTH,
        "sequence_count": len(calibration),
        "dtype": str(calibration.dtype),
        "seed": args.seed,
        "quotas": QUOTAS,
        "input_files": input_files,
        "input_sha256": input_hashes,
        "source_statistics": source_statistics,
        "sequences": list(all_metadata),
    }
    metadata_path.write_text(json.dumps(metadata_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    previews = []
    selected_sources = set()
    for sequence_index, (sequence, metadata) in enumerate(zip(all_sequences, all_metadata)):
        source = metadata["source"]
        if source in selected_sources:
            continue
        selected_sources.add(source)
        previews.append(
            {
                "sequence_index": sequence_index,
                "source": source,
                "decoded_prefix": tokenizer.decode(sequence[:512], skip_special_tokens=False),
            }
        )

    calibration_sha256 = sha256_file(calibration_path)
    validation_payload = {
        "path": str(calibration_path),
        "sha256": calibration_sha256,
        "shape": list(calibration.shape),
        "dtype": str(calibration.dtype),
        "device": str(calibration.device),
        "token_id_min": calibration.min().item(),
        "token_id_max": calibration.max().item(),
        "tokenizer_length": len(tokenizer),
        "unique_token_sequences": unique_sequences,
        "actual_source_counts": dict(Counter(item["source"] for item in all_metadata)),
        "source_statistics": source_statistics,
        "one_decoded_prefix_per_source": previews,
    }
    validation_path.write_text(json.dumps(validation_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved calibration: {calibration_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved validation: {validation_path}")
    print(f"Shape: {calibration.shape}; dtype: {calibration.dtype}")
    print(f"Token range: [{calibration.min().item()}, {calibration.max().item()}]")
    print(f"Unique sequences: {unique_sequences}")
    print(f"SHA-256: {calibration_sha256}")


if __name__ == "__main__":
    main()
