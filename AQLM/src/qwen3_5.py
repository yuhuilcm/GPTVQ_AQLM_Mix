from typing import Any, Optional

import torch
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding


QWEN3_5_MODEL_TYPES = ("qwen3_5", "qwen3_5_text")


def get_qwen3_5_text_config(config):
    return config.text_config if config.model_type == "qwen3_5" else config


def get_qwen3_5_language_model(model):
    if model.config.model_type == "qwen3_5":
        return model.model.language_model
    if model.config.model_type == "qwen3_5_text":
        return model.model
    raise ValueError(f"Not a Qwen3.5 model: {model.config.model_type}")


def get_qwen3_5_sequential_groups(layer):
    if layer.block_type == "full_attention":
        attention_groups = [
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ["self_attn.o_proj"],
        ]
    elif layer.block_type == "linear_attention":
        attention_groups = [
            [
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_b",
                "linear_attn.in_proj_a",
            ],
            ["linear_attn.out_proj"],
        ]
    else:
        raise ValueError(f"Unknown Qwen3.5 layer type: {layer.block_type}")
    return attention_groups + [["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


def build_qwen3_5_forward_args(
    config,
    hidden_states: torch.Tensor,
    layer_type: str,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    rotary_emb: Optional[Qwen3_5TextRotaryEmbedding] = None,
) -> dict[str, Any]:
    text_config = get_qwen3_5_text_config(config)
    batch_size, sequence_length = hidden_states.shape[:2]
    if attention_mask is None:
        attention_mask = torch.ones(
            batch_size, sequence_length, dtype=torch.long, device=hidden_states.device
        )
    if position_ids is None:
        position_ids = torch.arange(sequence_length, device=hidden_states.device).expand(batch_size, -1)
    if rotary_emb is None:
        rotary_emb = Qwen3_5TextRotaryEmbedding(text_config).to(hidden_states.device)
    rotary_position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    position_embeddings = rotary_emb(hidden_states, rotary_position_ids)
    mask_kwargs = {
        "config": text_config,
        "inputs_embeds": hidden_states,
        "attention_mask": attention_mask,
        "past_key_values": None,
        "position_ids": position_ids,
    }
    if layer_type == "full_attention":
        layer_attention_mask = create_causal_mask(**mask_kwargs)
    elif layer_type == "linear_attention":
        layer_attention_mask = create_recurrent_attention_mask(**mask_kwargs)
    else:
        raise ValueError(f"Unknown Qwen3.5 layer type: {layer_type}")
    return {
        "position_embeddings": position_embeddings,
        "attention_mask": layer_attention_mask,
        "position_ids": position_ids,
        "past_key_values": None,
        "use_cache": False,
    }


def forward_qwen3_5_layer(layer, hidden_states: torch.Tensor, **forward_args) -> torch.Tensor:
    output = layer(hidden_states, **forward_args)
    return output if isinstance(output, torch.Tensor) else output[0]
