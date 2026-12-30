import json
import os
import re
from collections import defaultdict
from typing import Optional

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers.activations import ACT2FN

from src.qwen4_moe_vendor import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

QWEN4_MOE_MODEL_TYPES = ("qwen4_moe",)
NGROUP_EXPERT_PATTERN = re.compile(r"^mlp\.experts\.(gate_up_proj|down_proj)\.(\d+)$")


def get_qwen4_moe_text_config(config):
    return config.text_config if config.model_type == "qwen4_moe" else config


def get_qwen4_moe_language_model(model):
    if model.config.model_type != "qwen4_moe":
        raise ValueError(f"Not a qwen4_moe model: {model.config.model_type}")
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


class Qwen4MoeExpertsAsLinears(nn.Module):
    """Drop-in replacement for Qwen4MoeTextExperts exposing each expert's 3D slice as a 2D nn.Linear.

    Lets AQLM's standard Hessian hooks, QuantizedLinear replacement and finetuning code
    operate on each routed expert without changing the MoE routing math.
    """

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.ModuleList(
            [nn.Linear(self.hidden_dim, 2 * self.intermediate_dim, bias=False) for _ in range(self.num_experts)]
        )
        self.down_proj = nn.ModuleList(
            [nn.Linear(self.intermediate_dim, self.hidden_dim, bias=False) for _ in range(self.num_experts)]
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @classmethod
    def from_fused(cls, fused_experts: nn.Module) -> "Qwen4MoeExpertsAsLinears":
        num_experts = fused_experts.num_experts
        hidden_dim = fused_experts.hidden_dim
        intermediate_dim = fused_experts.intermediate_dim
        simple_cfg = type(
            "Cfg",
            (),
            {
                "num_experts": num_experts,
                "hidden_size": hidden_dim,
                "moe_intermediate_size": intermediate_dim,
                "hidden_act": "silu",
            },
        )()
        module = cls(simple_cfg)
        module.act_fn = fused_experts.act_fn
        with torch.no_grad():
            for e in range(num_experts):
                module.gate_up_proj[e].weight.data.copy_(
                    fused_experts.gate_up_proj[e].detach().to(module.gate_up_proj[e].weight.dtype)
                )
                module.down_proj[e].weight.data.copy_(
                    fused_experts.down_proj[e].detach().to(module.down_proj[e].weight.dtype)
                )
        module.requires_grad_(False)
        return module.to(fused_experts.gate_up_proj.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = self.gate_up_proj[expert_idx](current_state).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = self.down_proj[expert_idx](current_hidden_states)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


def convert_qwen4_moe_experts_to_linears(model) -> int:
    text_model = get_qwen4_moe_language_model(model)
    converted = 0
    for layer in text_model.layers:
        experts = layer.mlp.experts
        if isinstance(experts, Qwen4MoeExpertsAsLinears):
            continue
        if not isinstance(experts.gate_up_proj, nn.Parameter):
            raise TypeError(f"Unexpected experts module type: {type(experts)}")
        layer.mlp.experts = Qwen4MoeExpertsAsLinears.from_fused(experts)
        converted += 1
    return converted


def is_qwen4_moe_quant_target(name: str, debug_max_experts: Optional[int] = None) -> bool:
    m = NGROUP_EXPERT_PATTERN.match(name)
    if m is not None:
        if debug_max_experts is not None and int(m.group(2)) >= debug_max_experts:
            return False
        return True
    return name in (
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_a",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    )


def get_qwen4_moe_target_names(layer: nn.Module, debug_max_experts: Optional[int] = None) -> list[str]:
    return [
        name
        for name, mod in layer.named_modules()
        if isinstance(mod, nn.Linear) and is_qwen4_moe_quant_target(name, debug_max_experts)
    ]


def get_qwen4_moe_sequential_groups(
    layer: nn.Module,
    expert_group_size: int = 64,
    debug_max_experts: Optional[int] = None,
) -> list[list[str]]:
    target_set = set(get_qwen4_moe_target_names(layer, debug_max_experts))
    groups = []

    def add_group(names):
        filtered = [n for n in names if n in target_set]
        if filtered:
            groups.append(filtered)

    if layer.layer_type == "linear_attention":
        add_group([
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_b",
            "linear_attn.in_proj_a",
        ])
        add_group(["linear_attn.out_proj"])
    else:
        add_group(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])
        add_group(["self_attn.o_proj"])

    add_group(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"])
    add_group(["mlp.shared_expert.down_proj"])

    for proj in ("gate_up_proj", "down_proj"):
        expert_ids = sorted(
            int(name.split(".")[-1])
            for name in target_set
            if name.startswith(f"mlp.experts.{proj}.")
        )
        for start in range(0, len(expert_ids), expert_group_size):
            chunk = expert_ids[start : start + expert_group_size]
            add_group([f"mlp.experts.{proj}.{e}" for e in chunk])
    return groups


def assign_cpu_param(model: nn.Module, name: str, tensor: torch.Tensor):
    module_path, attr = name.rsplit(".", 1)
    module = model.get_submodule(module_path)
    setattr(module, attr, nn.Parameter(tensor.contiguous(), requires_grad=False))


def load_qwen4_moe_model(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "eager",
    keep_vision: bool = False,
):
    config = Qwen4MoeConfig.from_pretrained(model_path, local_files_only=True)
    attn_impl = attn_implementation or "eager"
    config._attn_implementation = attn_impl
    if hasattr(config.text_config, "_attn_implementation"):
        config.text_config._attn_implementation = attn_impl

    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForConditionalGeneration(config)

    if not keep_vision:
        model.model.visual = None

    config._attn_implementation = attn_impl
    config.text_config._attn_implementation = attn_impl

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        weight_map = json.load(open(index_path, encoding="utf-8"))["weight_map"]
    else:
        raise FileNotFoundError(f"Expected sharded safetensors index at {index_path}")

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    ngram_name = None
    for name in params:
        if name.endswith("ple.ple_embedding.ngram_embedding.weight"):
            ngram_name = name
            break

    shard_offsets = {}
    ngram_total_rows = 0
    if ngram_name is not None:
        target_nrows, target_dim = params[ngram_name].shape
        ngram_prefix = ngram_name[: -len("weight")] + "shard_"
        shard_keys = sorted(
            (k for k in weight_map if k.startswith(ngram_prefix) and k.endswith(".weight")),
            key=lambda k: int(k[len(ngram_prefix) : -len(".weight")]),
        )
        if not shard_keys:
            raise RuntimeError(f"No ngram_embedding shards found for {ngram_name}")
        for k in shard_keys:
            with safe_open(os.path.join(model_path, weight_map[k]), framework="pt") as f:
                rows = f.get_slice(k).get_shape()[0]
            shard_offsets[k] = (ngram_total_rows, ngram_total_rows + rows)
            ngram_total_rows += rows
        if ngram_total_rows > target_nrows:
            raise RuntimeError(f"Shard rows {ngram_total_rows} exceed table rows {target_nrows}")
        ngram_table = torch.empty((target_nrows, target_dim), dtype=dtype, device="cpu")
        if ngram_total_rows < target_nrows:
            ngram_table[ngram_total_rows:].zero_()

    filled = set()
    consumed_ckpt_keys = set()
    files_to_keys = defaultdict(list)
    for ckpt_key, shard_file in weight_map.items():
        files_to_keys[shard_file].append(ckpt_key)

    for shard_file in sorted(files_to_keys):
        path = os.path.join(model_path, shard_file)
        with safe_open(path, framework="pt") as f:
            for ckpt_key in files_to_keys[shard_file]:
                if ckpt_key in shard_offsets:
                    start, end = shard_offsets[ckpt_key]
                    ngram_table[start:end].copy_(f.get_tensor(ckpt_key).to(dtype))
                    consumed_ckpt_keys.add(ckpt_key)
                elif ckpt_key in params:
                    assign_cpu_param(model, ckpt_key, f.get_tensor(ckpt_key).to(dtype))
                    filled.add(ckpt_key)
                    consumed_ckpt_keys.add(ckpt_key)
                elif ckpt_key in buffers:
                    t = f.get_tensor(ckpt_key)
                    if t.is_floating_point():
                        t = t.to(dtype)
                    b_path, b_attr = ckpt_key.rsplit('.', 1)
                    model.get_submodule(b_path)._buffers[b_attr] = t.contiguous()
                    consumed_ckpt_keys.add(ckpt_key)

    if ngram_name is not None:
        assign_cpu_param(model, ngram_name, ngram_table)
        filled.add(ngram_name)

    missing = [name for name, p in model.named_parameters() if p.is_meta or name not in filled]
    if missing:
        raise RuntimeError(f"Unfilled model parameters after safetensors load ({len(missing)}): {missing[:10]}")

    expected_ckpt_keys = {
        k for k in weight_map if k.startswith("model.language_model.") or k.startswith("lm_head.")
    }
    if not keep_vision:
        unconsumed = sorted(expected_ckpt_keys - consumed_ckpt_keys)
        if unconsumed:
            raise RuntimeError(f"Checkpoint language/lm_head keys not loaded ({len(unconsumed)}): {unconsumed[:10]}")

    model.requires_grad_(False)
    converted = convert_qwen4_moe_experts_to_linears(model)
    print(f"Loaded Qwen4Moe text model: filled {len(filled)} params, converted {converted} MoE expert modules to Linears")
    return model
