import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

DATASET_ROOT = Path("/data/yuhui/dataset")
AQLM_ROOT = Path("/data/yuhui/soft/AQLM")
CALIBRATION_DIR = DATASET_ROOT / "calibration"
CALIBRATION_PATH = CALIBRATION_DIR / "qwen3_8_n128_s2048.pt"
EXPECTED_COUNTS = {
    "chinese_general": 40,
    "english_general": 32,
    "python_code": 24,
    "math_reasoning": 16,
    "instruction_zh": 16,
}

sys.path.insert(0, str(AQLM_ROOT))
from src.datautils import get_loaders


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    metadata = json.loads(
        (CALIBRATION_DIR / "qwen3_8_n128_s2048_metadata.json").read_text(encoding="utf-8")
    )
    validation = json.loads(
        (CALIBRATION_DIR / "qwen3_8_n128_s2048_validation.json").read_text(encoding="utf-8")
    )
    data = torch.load(CALIBRATION_PATH, map_location="cpu", weights_only=True)
    digest = sha256_file(CALIBRATION_PATH)
    assert digest == validation["sha256"]
    assert data.shape == (128, 2048)
    assert data.dtype == torch.int64
    assert data.device.type == "cpu"
    assert data.min().item() >= 0
    assert data.max().item() < metadata["tokenizer_length"]
    assert len({tuple(row.tolist()) for row in data}) == 128
    assert len(metadata["sequences"]) == 128
    counts = dict(Counter(item["source"] for item in metadata["sequences"]))
    assert counts == EXPECTED_COUNTS, counts

    loaded = get_loaders(str(CALIBRATION_PATH), nsamples=128, seed=0, seqlen=2048)
    assert loaded.shape == (128, 2048)
    all_ids = torch.randperm(len(loaded))
    train_ids, val_ids = all_ids[16:], all_ids[:16]
    train_data = [loaded[i : i + 1] for i in train_ids]
    val_data = [loaded[i : i + 1] for i in val_ids]
    assert len(train_data) == 112 and len(val_data) == 16
    assert all(item.shape == (1, 2048) for item in train_data + val_data)

    print("Calibration:", CALIBRATION_PATH)
    print("Shape/dtype:", data.shape, data.dtype)
    print("Token range:", data.min().item(), data.max().item())
    print("Source counts:", counts)
    print("AQLM split: 112 train + 16 validation")
    print("SHA-256:", digest)


if __name__ == "__main__":
    main()
