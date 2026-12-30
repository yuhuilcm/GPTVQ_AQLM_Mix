import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from convert_to_hf import pack_int_data


def pack_4bit(data: torch.Tensor) -> torch.Tensor:
    assert data.ndim >= 1 and data.shape[-1] % 2 == 0
    assert int(data.min()) >= 0 and int(data.max()) <= 15
    data = data.to(torch.uint8)
    packed = (data[..., 0::2] | (data[..., 1::2] << 4)).contiguous()
    unpacked = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(data.shape)
    assert torch.equal(unpacked, data)
    return packed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=Path)
    parser.add_argument("quant_dir", type=Path)
    parser.add_argument("out_path", type=Path)
    args = parser.parse_args()

    quant_args = torch.load(args.quant_dir / "args.pt", map_location="cpu", weights_only=False)
    assert quant_args["max_layers"] is None
    num_codebooks = int(quant_args["num_codebooks"])
    assert num_codebooks in (2, 3), f"unsupported num_codebooks: {num_codebooks}"
    assert quant_args["nbits_per_codebook"] == 8
    assert quant_args["in_group_size"] == 8
    assert quant_args["out_group_size"] == 1
    assert quant_args["scale_nbits"] == 4

    config = AutoConfig.from_pretrained(args.model_path).to_diff_dict()
    layers_prefix = "model.language_model.layers"
    state = {}
    not_quantized = []

    for layer_index in range(64):
        layer = torch.load(
            args.quant_dir / f"{layer_index}.pth",
            map_location="cpu",
            weights_only=False,
        )
        for name, parameter in layer.named_parameters():
            if "quantized_weight." not in name:
                key = f"{layers_prefix}.{layer_index}.{name}"
                state[key] = parameter.data.to(torch.bfloat16).contiguous()
                not_quantized.append(key)
                continue

            name = name.replace("quantized_weight.", "")
            key = f"{layers_prefix}.{layer_index}.{name}"
            if name.endswith(".codes"):
                state[key] = pack_int_data(parameter.data, 8).contiguous()
            elif name.endswith(".scales_indices"):
                state[key] = pack_4bit(parameter.data)
            elif torch.is_floating_point(parameter.data):
                state[key] = parameter.data.to(torch.bfloat16).contiguous()
            else:
                raise TypeError(f"Unexpected quantized parameter: {key} {parameter.dtype}")
        print(f"Packed layer {layer_index}", flush=True)
        del layer

    for key, value in torch.load(
        args.quant_dir / "not_quantized_weights.pt",
        map_location="cpu",
        weights_only=False,
    ).items():
        state[key] = value.to(torch.bfloat16).contiguous()
        not_quantized.append(key)

    if "lm_head.weight" not in not_quantized:
        not_quantized.append("lm_head.weight")
    not_quantized.extend(
        name.removesuffix(".weight") for name in list(not_quantized) if name.endswith(".weight")
    )

    config["dtype"] = "bfloat16"
    config["torch_dtype"] = "bfloat16"
    config["text_config"]["dtype"] = "bfloat16"
    config["text_config"]["torch_dtype"] = "bfloat16"
    config["quantization_config"] = {
        "quant_method": "aqlm",
        "format_version": 1,
        "packed_format": f"aqlm-{num_codebooks}x8-scale4-nibble-v1",
        "num_codebooks": num_codebooks,
        "nbits_per_codebook": 8,
        "in_group_size": 8,
        "out_group_size": 1,
        "scale_nbits": 4,
        "codebook_value_nbits": 16,
        "codebook_value_num_groups": 1,
        "codes_dtype": "int8",
        "scale_index_pack_factor": 2,
        "scale_index_packing": (
            "Two 4-bit indices packed per uint8 along the last dimension; "
            "low nibble is the even index, high nibble is the odd index"
        ),
        "floating_point_dtype": "bfloat16",
        "effective_bits_per_weight": num_codebooks + 0.5,
        "linear_weights_not_to_quantize": not_quantized,
    }

    args.out_path.mkdir(parents=True, exist_ok=False)
    save_file(state, args.out_path / "model.safetensors", metadata={"format": "pt"})
    (args.out_path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    AutoTokenizer.from_pretrained(args.model_path).save_pretrained(args.out_path)
    GenerationConfig.from_pretrained(args.model_path).save_pretrained(args.out_path)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        source = args.model_path / name
        if source.is_file():
            shutil.copyfile(source, args.out_path / name)

    with safe_open(args.out_path / "model.safetensors", framework="pt", device="cpu") as weights:
        prefix = f"{layers_prefix}.0.linear_attn.in_proj_qkv"
        assert weights.get_slice(prefix + ".codes").get_dtype() == "I8"
        assert weights.get_slice(prefix + ".scales_indices").get_dtype() == "U8"
        assert weights.get_slice(prefix + ".codebooks").get_dtype() == "BF16"
        assert weights.get_slice("lm_head.weight").get_dtype() == "BF16"

    size_gib = (args.out_path / "model.safetensors").stat().st_size / 2**30
    print(f"Packed model: {args.out_path}")
    print(f"model.safetensors: {size_gib:.3f} GiB")


if __name__ == "__main__":
    main()
