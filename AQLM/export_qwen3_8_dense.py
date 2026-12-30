import argparse
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

from src.aq import QuantizedLinear
from src.modelutils import get_layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=Path)
    parser.add_argument("quant_dir", type=Path)
    parser.add_argument("out_path", type=Path)
    args = parser.parse_args()

    quant_args = torch.load(args.quant_dir / "args.pt", map_location="cpu", weights_only=False)
    assert quant_args["max_layers"] is None
    assert quant_args["num_codebooks"] == 3
    assert quant_args["scale_nbits"] == 4

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    layers = get_layers(model)
    assert len(layers) == 64

    total_quantized = 0
    for layer_index, target_layer in enumerate(layers):
        source_layer = torch.load(
            args.quant_dir / f"{layer_index}.pth",
            map_location="cpu",
            weights_only=False,
        )
        target_modules = dict(target_layer.named_modules())
        layer_count = 0
        for name, source_module in source_layer.named_modules():
            if not isinstance(source_module, QuantizedLinear):
                continue
            target_module = target_modules[name]
            assert isinstance(target_module, torch.nn.Linear), (layer_index, name)
            with torch.no_grad():
                weight = source_module.quantized_weight().to(torch.bfloat16)
                assert weight.shape == target_module.weight.shape
                assert torch.isfinite(weight).all(), (layer_index, name)
                target_module.weight.copy_(weight)
            layer_count += 1

        expected_count = 7 if target_layer.block_type == "full_attention" else 8
        assert layer_count == expected_count, (layer_index, layer_count)
        total_quantized += layer_count
        print(f"Exported dense layer {layer_index}: {layer_count} quantized Linear modules", flush=True)
        del source_layer

    assert total_quantized == 496, total_quantized
    model.config.dtype = "bfloat16"
    model.config.torch_dtype = torch.bfloat16
    if hasattr(model.config, "text_config"):
        model.config.text_config.dtype = "bfloat16"
        model.config.text_config.torch_dtype = torch.bfloat16

    args.out_path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out_path, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model_path).save_pretrained(args.out_path)
    GenerationConfig.from_pretrained(args.model_path).save_pretrained(args.out_path)
    print(f"Exported {total_quantized} dense Linear modules to {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
