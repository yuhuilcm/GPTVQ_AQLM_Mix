import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.aq import QuantizedLinear
from src.qwen4_moe import NGROUP_EXPERT_PATTERN


def main():
    parser = argparse.ArgumentParser(description="Streaming dense BF16 export for AQLM-quantized Qwen4Moe .pth layers.")
    parser.add_argument("model_path", type=Path)
    parser.add_argument("quant_dir", type=Path)
    parser.add_argument("out_path", type=Path)
    parser.add_argument("--max-shard-gb", type=float, default=4.0)
    args = parser.parse_args()

    assert args.out_path.resolve() != args.model_path.resolve()
    quant_args = torch.load(args.quant_dir / "args.pt", map_location="cpu", weights_only=False)
    layers_prefix = "model.language_model.layers"
    num_layers = 40
    cfg_json_path = args.model_path / "config.json"
    config = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    num_layers = int(config["text_config"]["num_hidden_layers"])

    index = json.loads((args.model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    original_layers_keys = {i: set() for i in range(num_layers)}
    non_layer_keys = []
    for key in weight_map:
        if key.startswith(f"{layers_prefix}."):
            li = int(key.split(".")[3])
            if 0 <= li < num_layers:
                original_layers_keys[li].add(key)
                continue
        non_layer_keys.append(key)

    shard_handles = {}

    def get_orig_tensor(key):
        shard = weight_map[key]
        if shard not in shard_handles:
            shard_handles[shard] = safe_open(str(args.model_path / shard), framework="pt", device="cpu")
        return shard_handles[shard].get_tensor(key)

    temp_files = []
    current_items = {}
    current_bytes = 0
    max_bytes = int(args.max_shard_gb * 1024**3)
    total_bytes = 0
    temp_counter = 0
    args.out_path.mkdir(parents=True, exist_ok=True)

    def flush_shard():
        nonlocal current_items, current_bytes, temp_counter
        if not current_items:
            return
        temp_counter += 1
        tmp_path = args.out_path / f".tmp-part-{temp_counter:05d}.safetensors"
        save_file(current_items, str(tmp_path), metadata={"format": "pt"})
        temp_files.append(tmp_path)
        current_items = {}
        current_bytes = 0

    def add_item(key, tensor):
        nonlocal current_bytes
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if current_items and current_bytes + nbytes > max_bytes:
            flush_shard()
        current_items[key] = tensor
        current_bytes += nbytes

    total_replaced = 0
    for li in range(num_layers):
        layer_pth = args.quant_dir / f"{li}.pth"
        overrides = {}
        if layer_pth.is_file():
            layer = torch.load(layer_pth, map_location="cpu", weights_only=False)
            expert_gate_up = {}
            expert_down = {}
            for mod_name, module in layer.named_modules():
                if not isinstance(module, QuantizedLinear):
                    continue
                w = module.quantized_weight().to(torch.bfloat16)
                assert torch.isfinite(w).all(), (li, mod_name)
                m = NGROUP_EXPERT_PATTERN.match(mod_name)
                if m:
                    expert_id = int(m.group(2))
                    if m.group(1) == "gate_up_proj":
                        expert_gate_up[expert_id] = w
                    else:
                        expert_down[expert_id] = w
                else:
                    overrides[f"{layers_prefix}.{li}.{mod_name}.weight"] = w
            del layer

            for proj_name, bucket in (("gate_up_proj", expert_gate_up), ("down_proj", expert_down)):
                if not bucket:
                    continue
                ckpt_key = f"{layers_prefix}.{li}.mlp.experts.{proj_name}"
                orig = get_orig_tensor(ckpt_key)
                assert orig.shape[0] >= max(bucket) + 1
                full = orig.clone()
                for eid, w in bucket.items():
                    assert w.shape == full[eid].shape, (li, proj_name, eid, w.shape, full[eid].shape)
                    full[eid].copy_(w)
                overrides[ckpt_key] = full
                print(f"Layer {li}: re-fused mlp.experts.{proj_name} with {len(bucket)} quantized experts", flush=True)

        for key in sorted(original_layers_keys[li]):
            if key in overrides:
                add_item(key, overrides[key])
                total_replaced += 1
            else:
                add_item(key, get_orig_tensor(key))
        print(f"Prepared layer {li} dense weights", flush=True)

    for key in sorted(non_layer_keys):
        add_item(key, get_orig_tensor(key))

    flush_shard()

    num_shards = len(temp_files)
    final_weight_map = {}
    total_size = 0
    for new_idx, tmp_path in enumerate(temp_files, start=1):
        new_name = f"model-{new_idx:05d}-of-{num_shards:05d}.safetensors"
        tmp_path.rename(args.out_path / new_name)
        with safe_open(str(args.out_path / new_name), framework="pt") as f:
            for k in f.keys():
                final_weight_map[k] = new_name
                t_shape = f.get_slice(k).get_shape()
                numel = math.prod(t_shape)
                total_size += numel * 2
        print(f"Wrote {new_name} ({sum(1 for v in final_weight_map.values() if v == new_name)} tensors)", flush=True)

    new_index = {"metadata": {"total_size": total_size}, "weight_map": final_weight_map}
    (args.out_path / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2), encoding="utf-8")

    config.pop("quantization_config", None)
    config["dtype"] = "bfloat16"
    if "torch_dtype" in config:
        config["torch_dtype"] = "bfloat16"
    if "text_config" in config:
        config["text_config"]["dtype"] = "bfloat16"
        config["text_config"]["torch_dtype"] = "bfloat16"
    (args.out_path / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    for item in args.model_path.iterdir():
        if item.name.startswith('.'):
            continue
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            if item.name in ("config.json",) or item.suffix in (".safetensors",):
                continue
            shutil.copy2(item, args.out_path / item.name)
        elif item.is_dir() and item.name == "tokenizer-compat":
            shutil.copytree(item, args.out_path / item.name, dirs_exist_ok=True)

    assert len(final_weight_map) == len(weight_map), (len(final_weight_map), len(weight_map))
    print(f"Exported dense BF16 model ({num_shards} shards, {total_size / 2**30:.2f} GiB) to {args.out_path}")
    print(f"Replaced {total_replaced} tensor keys with AQLM dequantized weights")


if __name__ == "__main__":
    main()
