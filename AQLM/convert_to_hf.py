import json
import os
import re
import shutil

import torch
import transformers
from tqdm.auto import trange
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, GenerationConfig


def transformers_major_version():
    return transformers.__version__.split(".")[0]

try:
    import safetensors
except ModuleNotFoundError:
    safetensors = None


def get_int_dtype(nbits: int) -> torch.dtype:
    if nbits <= 8:
        return torch.int8
    if nbits <= 16:
        return torch.int16
    if nbits <= 32:
        return torch.int32
    if nbits <= 64:
        return torch.int64
    raise ValueError(f"No dtype available for {nbits}-bit codebooks")


@torch.inference_mode()
def pack_int_data(data: torch.IntTensor, nbits: int) -> torch.IntTensor:
    data[data >= 2 ** (nbits - 1)] -= 2**nbits
    return data.to(get_int_dtype(nbits))


def get_num_layers(config) -> int:
    match config.model_type:
        case "qwen3_5":
            return config.text_config.num_hidden_layers
        case "llama" | "mistral" | "mixtral" | "gemma" | "phi3" | "qwen2" | "qwen3_5_text":
            return config.num_hidden_layers
        case unknown_type:
            raise NotImplementedError(f"Can't get number of layers for {unknown_type}")


def get_layers_prefix(config) -> str:
    match config.model_type:
        case "qwen3_5":
            return "model.language_model.layers"
        case "llama" | "mistral" | "mixtral" | "gemma" | "phi3" | "qwen2" | "qwen3_5_text":
            return "model.layers"
        case unknown_type:
            raise NotImplementedError(f"Can't get layers prefix for {unknown_type}")


def get_converted_state_dict(
    config,
    nbits: int,
    in_path: os.PathLike,
    max_layers: int | None = None,
    save_dtype: torch.dtype = torch.float16,
) -> [dict, list[str]]:
    state_dict = {}
    linear_weights_not_to_quantize = []

    num_layers = get_num_layers(config) if max_layers is None else max_layers
    layers_prefix = get_layers_prefix(config)

    for i in trange(num_layers):
        layer = torch.load(os.path.join(in_path, f"{i}.pth"), weights_only=False)
        for name, p in layer.named_parameters():
            if torch.is_floating_point(p.data):
                p.data = p.data.half() if "quantized_weight." in name else p.data.to(save_dtype)
            else:
                p.data = pack_int_data(p.data, nbits)
            if "quantized_weight." not in name:
                linear_weights_not_to_quantize.append(f"{layers_prefix}.{i}.{name}")
            else:
                name = re.sub("quantized_weight.", "", name)
            state_dict[f"{layers_prefix}.{i}.{name}"] = p.data

    non_quantized_weights = torch.load(
        os.path.join(in_path, "not_quantized_weights.pt"), weights_only=False
    )
    for key, value in non_quantized_weights.items():
        state_dict[key] = value.to(save_dtype)
        linear_weights_not_to_quantize.append(key)

    if "lm_head.weight" not in linear_weights_not_to_quantize:
        linear_weights_not_to_quantize.append("lm_head.weight")
    linear_weights_not_to_quantize.extend(
        name.removesuffix(".weight") for name in list(linear_weights_not_to_quantize) if name.endswith(".weight")
    )

    return state_dict, linear_weights_not_to_quantize


def get_metadata(in_path: os.PathLike) -> dict:
    quant_args = torch.load(os.path.join(in_path, "args.pt"), weights_only=False)
    return {
        "nbits_per_codebook": quant_args["nbits_per_codebook"],
        "num_codebooks": quant_args["num_codebooks"],
        "out_group_size": quant_args["out_group_size"],
        "in_group_size": quant_args["in_group_size"],
    }


def update_config(
    config_dict: dict,
    aqlm_metadata: dict[str, int],
    linear_weights_not_to_quantize: list[str],
    max_layers: int | None = None,
    save_dtype: torch.dtype = torch.float16,
):
    config_dict["quantization_config"] = {
        "quant_method": "aqlm",
        "nbits_per_codebook": aqlm_metadata["nbits_per_codebook"],
        "num_codebooks": aqlm_metadata["num_codebooks"],
        "out_group_size": aqlm_metadata["out_group_size"],
        "in_group_size": aqlm_metadata["in_group_size"],
        "linear_weights_not_to_quantize": linear_weights_not_to_quantize,
    }
    dtype_name = str(save_dtype).removeprefix("torch.")
    config_dict["dtype"] = dtype_name
    config_dict["torch_dtype"] = dtype_name
    if "text_config" in config_dict:
        config_dict["text_config"]["dtype"] = dtype_name
    if max_layers is not None:
        layer_config = config_dict.get("text_config", config_dict)
        layer_config["num_hidden_layers"] = max_layers
        if "layer_types" in layer_config:
            layer_config["layer_types"] = layer_config["layer_types"][:max_layers]
    return config_dict


def add_inference_code(model_type: str, save_path: os.PathLike):
    if os.path.isdir(f"./transformers/{model_type}"):
        shutil.copytree(f"./transformers/{model_type}", save_path, dirs_exist_ok=True)
    else:
        print(f"No predefined PreTrainedModel exists for {model_type}. You'll have to copy-paste some code yourself.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(add_help=True)

    parser.add_argument(
        "model",
        type=str,
        help="Path to the model to base config on, as in AutoConfig.from_pretrained()",
    )
    parser.add_argument(
        "in_path",
        type=str,
        help="Path of the checkpoint to convert",
    )
    parser.add_argument(
        "out_path",
        type=str,
        help="Path to save HF compatible checkpoint to",
    )
    parser.add_argument(
        "--save_safetensors",
        action="store_true",
        help="Whether to save in safetensors format",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Whether to trust remote code",
    )
    parser.add_argument(
        "--load_model",
        action="store_true",
        help="Whether to load model",
    )
    parser.add_argument(
        "--save_tokenizer",
        action="store_true",
        help="Whether to save tokenizer",
    )
    parser.add_argument("--max_layers", type=int, default=None, help="Convert only the first N decoder layers")
    parser.add_argument("--save_dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    save_dtype = getattr(torch, args.save_dtype)

    old_config = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    metadata = get_metadata(args.in_path)
    model_class = AutoModelForImageTextToText if old_config.model_type == "qwen3_5" else AutoModelForCausalLM
    dtype_kwarg = "dtype" if int(transformers_major_version()) >= 5 else "torch_dtype"

    # load dummy model
    if args.load_model:
        model = model_class.from_pretrained(
            args.model,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=True,
            **{dtype_kwarg: save_dtype},
        )

    state_dict, linear_weights_not_to_quantize = get_converted_state_dict(
        old_config, metadata["nbits_per_codebook"], args.in_path, args.max_layers, save_dtype
    )
    os.makedirs(args.out_path, exist_ok=True)
    torch.save(state_dict, os.path.join(args.out_path, "pytorch_model.bin"))

    new_config_dict = update_config(
        old_config.to_diff_dict(), metadata, linear_weights_not_to_quantize, args.max_layers, save_dtype
    )
    with open(os.path.join(args.out_path, "config.json"), "w") as config_file:
        json.dump(new_config_dict, config_file, indent=4)

    # convert to safetensors
    if args.save_safetensors:
        assert safetensors
        model = model_class.from_pretrained(
            args.out_path,
            trust_remote_code=True,
            **{dtype_kwarg: save_dtype},
        )
        for name, parameter in model.named_parameters():
            if name.endswith(("codebooks", "scales")):
                parameter.data = parameter.data.half()
        shutil.rmtree(args.out_path)
        model.save_pretrained(args.out_path)

    if args.save_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.save_pretrained(args.out_path)

    GenerationConfig.from_pretrained(args.model).save_pretrained(args.out_path)
