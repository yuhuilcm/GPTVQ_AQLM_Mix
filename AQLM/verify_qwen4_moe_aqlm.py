import argparse
from pathlib import Path

import torch

from src.aq import QuantizedLinear, QuantizedWeight
from src.qwen4_moe import get_qwen4_moe_target_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("quant_dir", type=Path)
    parser.add_argument("--expected-layers", type=int, required=True)
    parser.add_argument("--expected-codebooks", type=int, default=3)
    parser.add_argument("--expected-scale-nbits", type=int, default=None)
    args = parser.parse_args()

    quant_dir = args.quant_dir.resolve()
    args_path = quant_dir / "args.pt"
    assert args_path.is_file(), f"Missing {args_path}"
    quant_args = torch.load(args_path, map_location="cpu", weights_only=False)
    assert quant_args["num_codebooks"] == args.expected_codebooks
    assert quant_args["nbits_per_codebook"] == 8
    assert quant_args["in_group_size"] == 8
    if args.expected_scale_nbits is not None:
        assert quant_args.get("scale_nbits", 0) == args.expected_scale_nbits

    total_quantized = 0
    for layer_index in range(args.expected_layers):
        path = quant_dir / f"{layer_index}.pth"
        assert path.is_file(), f"Missing {path}"
        assert path.stat().st_size < 20 * 1024**3, f"{path} unexpectedly large (ngram table pickled?)"
        layer = torch.load(path, map_location="cpu", weights_only=False)
        quant_weights = [m for m in layer.modules() if isinstance(m, QuantizedWeight)]
        q_linears = [m for m in layer.modules() if isinstance(m, QuantizedLinear)]
        assert len(quant_weights) == len(q_linears) > 0, (layer_index, len(quant_weights))
        plain_targets = [
            name for name in get_qwen4_moe_target_names(layer)
            if not isinstance(layer.get_submodule(name), QuantizedLinear)
        ]
        plain_non_expert = [n for n in plain_targets if not n.startswith("mlp.experts.")]
        assert not plain_non_expert, f"Layer {layer_index} has unquantized non-expert targets: {plain_non_expert}"
        if plain_targets:
            print(f"Layer {layer_index}: {len(plain_targets)} expert Linears kept BF16")
        for qw in quant_weights:
            assert qw.num_codebooks == args.expected_codebooks
            assert qw.nbits_per_codebook == 8
            assert qw.in_group_size == 8
        if getattr(layer, "ple", None) is not None:
            ngram_mod = layer.ple.ple_embedding._modules.get("ngram_embedding")
            assert ngram_mod is None, f"Layer {layer_index} .pth should not serialize ngram_embedding table"
        total_quantized += len(quant_weights)
        print(f"Layer {layer_index}: {len(q_linears)} QuantizedLinear modules OK")

    assert (quant_dir / "args.pt").is_file()
    print(f"Verified {args.expected_layers} layers, {total_quantized} QuantizedLinear modules in {quant_dir}")


if __name__ == "__main__":
    main()
