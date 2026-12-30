import argparse
import json
import os
import time
from argparse import Namespace
from contextlib import ExitStack

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig

from aq_engine import AQEngine
from src.aq import QuantizedLinear, QuantizedWeight
from src.qwen3_5 import (
    build_qwen3_5_forward_args,
    forward_qwen3_5_layer,
    get_qwen3_5_sequential_groups,
    get_qwen3_5_text_config,
)


class _XTXWrapper(nn.Module):
    def __init__(self, wrapped_layer: nn.Linear, engine: AQEngine):
        super().__init__()
        self.wrapped_layer = wrapped_layer
        self.engine = engine

    def forward(self, inputs, *args, **kwargs):
        self.engine.add_batch(inputs)
        return self.wrapped_layer(inputs, *args, **kwargs)


def load_decoder_layer(model_path, text_config, layer_index, device, dtype):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    with open(os.path.join(model_path, "model.safetensors.index.json")) as index_file:
        weight_map = json.load(index_file)["weight_map"]
    prefix = f"model.language_model.layers.{layer_index}."
    layer_keys = [key for key in weight_map if key.startswith(prefix)]
    if not layer_keys:
        raise ValueError(f"No weights found for layer {layer_index}")
    state_dict = {}
    with ExitStack() as stack:
        handles = {}
        for key in layer_keys:
            filename = weight_map[key]
            if filename not in handles:
                handles[filename] = stack.enter_context(
                    safe_open(os.path.join(model_path, filename), framework="pt", device="cpu")
                )
            state_dict[key.removeprefix(prefix)] = handles[filename].get_tensor(key)
    layer = Qwen3_5DecoderLayer(text_config, layer_index)
    layer.load_state_dict(state_dict, strict=True)
    return layer.to(device=device, dtype=dtype).eval()


def run_layer(layer, inputs, config):
    outputs = []
    with torch.no_grad():
        for sample in inputs:
            sample = sample.unsqueeze(0).to(device=next(layer.parameters()).device)
            forward_args = build_qwen3_5_forward_args(config, sample, layer.block_type)
            outputs.append(forward_qwen3_5_layer(layer, sample, **forward_args).cpu())
    return torch.cat(outputs)


def replace_linear(layer, name, replacement):
    parent_name, _, child_name = name.rpartition(".")
    parent = layer.get_submodule(parent_name) if parent_name else layer
    original = getattr(parent, child_name)
    setattr(parent, child_name, replacement)
    return original


def quantize_group(layer, names, calibration_inputs, config, args):
    engines = {name: AQEngine(layer.get_submodule(name)) for name in names}
    wrappers = {}
    for name, engine in engines.items():
        original = layer.get_submodule(name)
        wrapper = _XTXWrapper(original, engine)
        replace_linear(layer, name, wrapper)
        wrappers[name] = (original, wrapper)
    try:
        run_layer(layer, calibration_inputs, config)
    finally:
        for name, (original, _) in wrappers.items():
            replace_linear(layer, name, original)
    for name, engine in engines.items():
        original = wrappers[name][0]
        print(f"Quantizing {name}: {tuple(original.weight.shape)}", flush=True)
        quantized_weight = engine.quantize(args=args, verbose=True)
        replacement = QuantizedLinear(quantized_weight, original.bias).to(dtype=original.weight.dtype)
        replace_linear(layer, name, replacement)
        print(
            f"  average bits: {quantized_weight.estimate_nbits_per_parameter():.4f}",
            flush=True,
        )
    del engines, wrappers
    torch.cuda.empty_cache()


def output_metrics(reference, quantized):
    reference_float = reference.float()
    quantized_float = quantized.float()
    difference = quantized_float - reference_float
    return {
        "max_abs_diff": difference.abs().max().item(),
        "mean_abs_diff": difference.abs().mean().item(),
        "relative_l2": (difference.norm() / reference_float.norm().clamp_min(1e-12)).item(),
        "cosine_similarity": torch.nn.functional.cosine_similarity(
            reference_float.flatten(), quantized_float.flatten(), dim=0
        ).item(),
        "finite": torch.isfinite(quantized_float).all().item(),
    }


def quantization_args(args, device):
    return Namespace(
        devices=[device],
        out_group_size=1,
        in_group_size=args.in_group_size,
        num_codebooks=args.num_codebooks,
        nbits_per_codebook=args.nbits_per_codebook,
        codebook_value_nbits=16,
        codebook_value_num_groups=1,
        scale_nbits=0,
        init_max_iter=args.init_max_iter,
        init_max_points_per_centroid=args.init_max_points_per_centroid,
        init_block_size_vals=2**26,
        use_faiss=False,
        lr=1e-4,
        steps_per_epoch=args.steps_per_epoch,
        max_epochs=args.max_epochs,
        relative_mse_tolerance=None,
        print_frequency=1,
        beam_size=1,
    )


def checkpoint_path(output_dir, layer_index):
    return os.path.join(output_dir, f"layer_{layer_index}_quantized.pth")


def reload_and_verify(path, config, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    layer = payload["layer"].to(device).eval()
    eval_input = payload["eval_input"].to(device)
    forward_args = build_qwen3_5_forward_args(config, eval_input, layer.block_type)
    with torch.no_grad():
        reloaded_output = forward_qwen3_5_layer(layer, eval_input, **forward_args).cpu()
    torch.testing.assert_close(reloaded_output, payload["quantized_output"], rtol=0, atol=0)
    metrics = output_metrics(payload["reference_output"], reloaded_output)
    print(
        f"Reloaded layer {payload['layer_index']} ({layer.block_type}): "
        f"exact checkpoint match; metrics={metrics}",
        flush=True,
    )
    block_type = layer.block_type
    del layer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "layer_index": payload["layer_index"],
        "block_type": block_type,
        "checkpoint": path,
        "reload_exact_match": True,
        **metrics,
    }


def quantize_and_verify(model_path, layer_index, config, device, args):
    started = time.time()
    dtype = torch.bfloat16
    layer = load_decoder_layer(model_path, get_qwen3_5_text_config(config), layer_index, device, dtype)
    generator = torch.Generator().manual_seed(args.seed + layer_index)
    eval_input = torch.randn(
        1,
        args.sequence_length,
        config.text_config.hidden_size,
        generator=generator,
    ).to(dtype=dtype)
    calibration_inputs = torch.randn(
        args.calibration_samples,
        args.sequence_length,
        config.text_config.hidden_size,
        generator=generator,
    ).to(dtype=dtype)
    reference_output = run_layer(layer, eval_input, config)
    groups = get_qwen3_5_sequential_groups(layer)
    expected_quantized_layers = sum(map(len, groups))
    for names in groups:
        quantize_group(layer, names, calibration_inputs, config, quantization_args(args, device))
    quantized_modules = [module for module in layer.modules() if isinstance(module, QuantizedWeight)]
    remaining_linears = [name for name, module in layer.named_modules() if isinstance(module, nn.Linear)]
    assert len(quantized_modules) == expected_quantized_layers
    assert not remaining_linears, remaining_linears
    quantized_output = run_layer(layer, eval_input, config)
    metrics = output_metrics(reference_output, quantized_output)
    assert metrics["finite"]
    os.makedirs(args.output_dir, exist_ok=True)
    path = checkpoint_path(args.output_dir, layer_index)
    payload = {
        "format_version": 1,
        "source_model": model_path,
        "layer_index": layer_index,
        "block_type": layer.block_type,
        "layer": layer.to("cpu"),
        "eval_input": eval_input,
        "reference_output": reference_output,
        "quantized_output": quantized_output,
        "quantization_config": {
            "num_codebooks": args.num_codebooks,
            "nbits_per_codebook": args.nbits_per_codebook,
            "in_group_size": args.in_group_size,
            "out_group_size": 1,
        },
        "metrics": metrics,
    }
    temporary_path = path + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)
    del layer, payload
    torch.cuda.empty_cache()
    result = reload_and_verify(path, config, device)
    result["elapsed_seconds"] = time.time() - started
    result["quantized_linear_layers"] = expected_quantized_layers
    result["checkpoint_size_mb"] = os.path.getsize(path) / 2**20
    print(f"Saved {path}; elapsed={result['elapsed_seconds']:.1f}s", flush=True)
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/models/Qwen3.8-27B")
    parser.add_argument("--output-dir", default="/data/yuhui/soft/AQLM/poc_output")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--calibration-samples", type=int, default=4)
    parser.add_argument("--num-codebooks", type=int, default=2)
    parser.add_argument("--nbits-per-codebook", type=int, default=8)
    parser.add_argument("--in-group-size", type=int, default=8)
    parser.add_argument("--init-max-iter", type=int, default=3)
    parser.add_argument("--init-max-points-per-centroid", type=int, default=16)
    parser.add_argument("--steps-per-epoch", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reload-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    config.text_config._attn_implementation = "eager"
    if args.reload_only:
        results = [reload_and_verify(checkpoint_path(args.output_dir, index), config, device) for index in args.layers]
    else:
        results = [
            quantize_and_verify(args.model, index, config, device, args)
            for index in args.layers
        ]
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as summary_file:
        json.dump(results, summary_file, indent=2)
    print(json.dumps(results, indent=2))
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
