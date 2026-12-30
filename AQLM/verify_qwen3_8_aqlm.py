import argparse
import hashlib
from pathlib import Path

import torch
from src.aq import QuantizedWeight


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("quant_dir", type=Path)
    parser.add_argument("--expected-layers", type=int, required=True, choices=(1, 64))
    parser.add_argument("--expected-codebooks", type=int, required=True, choices=(2, 3, 4))
    parser.add_argument("--expected-nsamples", type=int, default=128)
    args = parser.parse_args()

    quant_dir = args.quant_dir.resolve()
    quant_args = torch.load(quant_dir / "args.pt", map_location="cpu", weights_only=False)
    expected_max_layers = 1 if args.expected_layers == 1 else None
    assert quant_args["max_layers"] == expected_max_layers, quant_args["max_layers"]
    assert quant_args["nsamples"] == args.expected_nsamples
    assert quant_args["model_seqlen"] == 2048
    assert quant_args["val_size"] == 16
    assert quant_args["num_codebooks"] == args.expected_codebooks
    assert quant_args["nbits_per_codebook"] == 8
    assert quant_args["in_group_size"] == 8
    assert quant_args["finetune_max_epochs"] == 3
    assert (quant_dir / "not_quantized_weights.pt").is_file()

    total_quantized = 0
    for layer_index in range(args.expected_layers):
        path = quant_dir / f"{layer_index}.pth"
        assert path.is_file(), path
        layer = torch.load(path, map_location="cpu", weights_only=False)
        quantized = [module for module in layer.modules() if isinstance(module, QuantizedWeight)]
        linear = [module for module in layer.modules() if isinstance(module, torch.nn.Linear)]
        block_type = getattr(layer, "block_type", None)
        expected_count = 7 if block_type == "full_attention" else 8
        assert len(quantized) == expected_count, (layer_index, block_type, len(quantized))
        assert not linear, (layer_index, len(linear))
        total_quantized += len(quantized)

    print("Checkpoint directory:", quant_dir)
    print("Verified layers:", args.expected_layers)
    print("Codebooks per linear:", args.expected_codebooks)
    print("QuantizedWeight modules:", total_quantized)
    print("Layer 0 SHA-256:", sha256_file(quant_dir / "0.pth"))


if __name__ == "__main__":
    main()
