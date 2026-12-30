import argparse
import hashlib
import json
import os
import time

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

from poc_qwen3_5 import (
    load_decoder_layer,
    output_metrics,
    quantization_args,
    quantize_group,
    run_layer,
)
from src.qwen3_5 import get_qwen3_5_sequential_groups, get_qwen3_5_text_config


DEFAULT_TEXTS = [
    "人工智能模型的量化需要在压缩率、推理速度和模型精度之间取得平衡。AQLM 使用加性码本表示权重，并通过校准数据减小激活误差。",
    "Additive quantization represents weights as sums of codebook vectors. Calibration data helps preserve the behavior of the original language model.",
    "def quantize(values, scale):\n    codes = torch.round(values / scale).clamp(-8, 7)\n    return codes.to(torch.int8), scale\n",
    "请分析这段技术方案：先逐层收集线性层输入的二阶统计量，再优化码本和编码，最后保存量化层并验证重载后的输出。",
]


def make_real_text_inputs(model_path, sequence_length, num_samples):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_rows = []
    texts = []
    for sample_index in range(num_samples):
        text = DEFAULT_TEXTS[sample_index % len(DEFAULT_TEXTS)]
        repetitions = 1
        while True:
            repeated_text = "\n\n".join([text] * repetitions)
            token_ids = tokenizer(repeated_text, add_special_tokens=True)["input_ids"]
            if len(token_ids) >= sequence_length:
                token_rows.append(token_ids[:sequence_length])
                texts.append(repeated_text)
                break
            repetitions += 1
    token_ids = torch.tensor(token_rows, dtype=torch.long)
    with open(os.path.join(model_path, "model.safetensors.index.json")) as index_file:
        weight_map = json.load(index_file)["weight_map"]
    embedding_key = "model.language_model.embed_tokens.weight"
    with safe_open(
        os.path.join(model_path, weight_map[embedding_key]), framework="pt", device="cpu"
    ) as handle:
        embedding_weight = handle.get_tensor(embedding_key)
    initial_input = torch.nn.functional.embedding(token_ids, embedding_weight)
    digest = hashlib.sha256(token_ids.numpy().tobytes()).hexdigest()
    return initial_input, {
        "format_version": 1,
        "source_model": model_path,
        "sequence_length": sequence_length,
        "num_samples": num_samples,
        "token_ids": token_ids,
        "texts": texts,
        "token_digest": digest,
        "initial_input": initial_input,
    }


def prepare_inputs(model_path, output_dir, sequence_length, num_samples, resume):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "real_text_inputs.pt")
    if resume:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert payload["source_model"] == model_path
        assert payload["sequence_length"] == sequence_length
        assert payload["num_samples"] == num_samples
        return payload["initial_input"], payload
    if os.path.exists(path):
        raise FileExistsError(f"Input checkpoint already exists: {path}; use --resume or a new output directory")
    initial_input, payload = make_real_text_inputs(model_path, sequence_length, num_samples)
    torch.save(payload, path)
    return initial_input, payload


def layer_checkpoint_path(output_dir, layer_index):
    return os.path.join(output_dir, f"layer_{layer_index}_pipeline.pth")


def quantization_config(args):
    return {
        "num_codebooks": args.num_codebooks,
        "nbits_per_codebook": args.nbits_per_codebook,
        "in_group_size": args.in_group_size,
        "out_group_size": 1,
        "init_max_iter": args.init_max_iter,
        "init_max_points_per_centroid": args.init_max_points_per_centroid,
        "steps_per_epoch": args.steps_per_epoch,
        "max_epochs": args.max_epochs,
        "seed": args.seed,
    }


def verify_checkpoint(payload, config, device):
    layer = payload["layer"].to(device).eval()
    actual_output = run_layer(layer, payload["quantized_input"], config)
    torch.testing.assert_close(actual_output, payload["quantized_output"], rtol=0, atol=0)
    block_type = layer.block_type
    del layer
    torch.cuda.empty_cache()
    return actual_output, block_type


def quantize_pipeline_layer(layer_index, reference_input, quantized_input, config, device, args, input_digest):
    started = time.time()
    layer = load_decoder_layer(args.model, get_qwen3_5_text_config(config), layer_index, device, torch.bfloat16)
    reference_output = run_layer(layer, reference_input, config)
    local_reference_output = run_layer(layer, quantized_input, config)
    groups = get_qwen3_5_sequential_groups(layer)
    torch.manual_seed(args.seed + layer_index)
    for names in groups:
        quantize_group(layer, names, quantized_input, config, quantization_args(args, device))
    quantized_output = run_layer(layer, quantized_input, config)
    assert quantized_output.shape == reference_output.shape
    assert torch.isfinite(quantized_output.float()).all()
    metrics = {
        "local": output_metrics(local_reference_output, quantized_output),
        "cumulative": output_metrics(reference_output, quantized_output),
    }
    payload = {
        "format_version": 2,
        "source_model": args.model,
        "layer_index": layer_index,
        "block_type": layer.block_type,
        "layer": layer.to("cpu"),
        "reference_input": reference_input,
        "quantized_input": quantized_input,
        "reference_output": reference_output,
        "quantized_output": quantized_output,
        "metrics": metrics,
        "quantization_config": quantization_config(args),
        "token_digest": input_digest,
    }
    path = layer_checkpoint_path(args.output_dir, layer_index)
    temporary_path = path + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)
    del layer
    torch.cuda.empty_cache()
    reloaded = torch.load(path, map_location="cpu", weights_only=False)
    verify_checkpoint(reloaded, config, device)
    print(
        f"Layer {layer_index} ({payload['block_type']}) saved and reloaded; "
        f"local={metrics['local']}; cumulative={metrics['cumulative']}",
        flush=True,
    )
    return reference_output, quantized_output, {
        "layer_index": layer_index,
        "block_type": payload["block_type"],
        "status": "quantized",
        "checkpoint": path,
        "elapsed_seconds": time.time() - started,
        **metrics,
    }


def resume_pipeline_layer(layer_index, config, device, args, input_digest):
    path = layer_checkpoint_path(args.output_dir, layer_index)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["source_model"] == args.model
    assert payload["token_digest"] == input_digest
    assert payload["quantization_config"] == quantization_config(args)
    quantized_output, block_type = verify_checkpoint(payload, config, device)
    assert torch.isfinite(quantized_output.float()).all()
    print(
        f"Layer {layer_index} ({block_type}) resumed with exact output match; "
        f"cumulative={payload['metrics']['cumulative']}",
        flush=True,
    )
    return payload["reference_output"], quantized_output, {
        "layer_index": layer_index,
        "block_type": block_type,
        "status": "resumed",
        "checkpoint": path,
        **payload["metrics"],
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/models/Qwen3.8-27B")
    parser.add_argument("--output-dir", default="/data/yuhui/soft/AQLM/poc_pipeline_output")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3])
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
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    assert args.layers == list(range(len(args.layers))), "Layers must be contiguous and start at layer 0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    config.text_config._attn_implementation = "eager"
    initial_input, input_payload = prepare_inputs(
        args.model, args.output_dir, args.sequence_length, args.calibration_samples, args.resume
    )
    reference_input = initial_input
    quantized_input = initial_input
    results = []
    for layer_index in args.layers:
        path = layer_checkpoint_path(args.output_dir, layer_index)
        if args.resume and os.path.exists(path):
            reference_input, quantized_input, result = resume_pipeline_layer(
                layer_index, config, device, args, input_payload["token_digest"]
            )
        else:
            if os.path.exists(path):
                raise FileExistsError(f"Layer checkpoint already exists: {path}; use --resume or a new output directory")
            reference_input, quantized_input, result = quantize_pipeline_layer(
                layer_index,
                reference_input,
                quantized_input,
                config,
                device,
                args,
                input_payload["token_digest"],
            )
        results.append(result)
    final_metrics = output_metrics(reference_input, quantized_input)
    assert torch.isfinite(quantized_input.float()).all()
    summary = {
        "layers": results,
        "final_layer": args.layers[-1],
        "final_cumulative_metrics": final_metrics,
        "real_text_input": True,
        "save_and_reload_verified": True,
    }
    summary_path = os.path.join(args.output_dir, "pipeline_summary.json")
    with open(summary_path, "w") as summary_file:
        json.dump(summary, summary_file, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Pipeline summary saved to {summary_path}")


if __name__ == "__main__":
    main()
