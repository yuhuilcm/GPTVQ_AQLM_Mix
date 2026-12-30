from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_outputs import ModelOutput
from transformers.utils import logging
from transformers.utils.generic import is_flash_attention_requested

try:
    from transformers.cache_utils import ALL_COMPRESSED_CACHES
except ImportError:
    ALL_COMPRESSED_CACHES = ()

logger = logging.get_logger(__name__)


@dataclass
class MultimodalMoeBaseModelOutputWithPast(ModelOutput):
    last_hidden_state: torch.FloatTensor | None = None
    cache: Cache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    router_logits: tuple[torch.Tensor] | None = None
    image_outputs: Optional[object] = None
    video_outputs: Optional[object] = None
    audio_outputs: Optional[object] = None


@dataclass
class MultimodalMoeCausalLMOutputWithPast(ModelOutput):
    loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    cache: Cache | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    router_logits: tuple[torch.Tensor] | None = None
    image_outputs: Optional[object] = None
    video_outputs: Optional[object] = None
    audio_outputs: Optional[object] = None


def slice_logits_to_keep(hidden_states: torch.Tensor, logits_to_keep: int | torch.Tensor) -> torch.Tensor:
    if isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 2:
        if logits_to_keep.dtype == torch.bool:
            return hidden_states[logits_to_keep]
        return torch.take_along_dim(hidden_states, logits_to_keep[..., None], dim=1)

    if isinstance(logits_to_keep, int):
        logits_to_keep = slice(-logits_to_keep, None)
    return hidden_states[:, logits_to_keep, :]


def build_selection_mask(topk_indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)
    safe_indices = topk_indices.clamp(0, kv_length - 1)
    selected_counts = torch.zeros(
        *topk_indices.shape[:-1], kv_length, dtype=torch.int32, device=topk_indices.device
    )
    if kv_length > 0:
        selected_counts.scatter_add_(-1, safe_indices.long(), topk_valid.int())
    return selected_counts.ne(0)


def build_attention_mask_from_topk(
    config,
    topk_indices: torch.Tensor,
    query_states: torch.Tensor,
    kv_length: int,
) -> torch.Tensor | None:
    if is_flash_attention_requested(config):
        return None
    mask = build_selection_mask(topk_indices, kv_length)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if config._attn_implementation == "sdpa":
        return mask
    min_dtype = torch.finfo(query_states.dtype).min
    mask = torch.where(mask, torch.full((), 0.0, device=query_states.device, dtype=query_states.dtype), min_dtype)
    return mask


def _create_varlen_compression_mask(
    inputs_embeds: torch.Tensor,
    cu_seq_lens_q: torch.IntTensor,
    group_size: int,
) -> torch.Tensor:
    query_length = inputs_embeds.shape[1]
    device = inputs_embeds.device
    cu_seq_lens_q = cu_seq_lens_q.to(device=device, dtype=torch.long)
    lengths = cu_seq_lens_q.diff()
    offsets = F.pad((lengths // group_size + 1).cumsum(0), (1, 0)) * group_size - cu_seq_lens_q
    positions = torch.arange(query_length, device=device)
    sequence_ids = torch.searchsorted(cu_seq_lens_q[1:], positions, right=True)
    counts = positions + offsets[sequence_ids] + 1
    capacity = (cu_seq_lens_q.numel() - 2) * group_size
    return torch.cat((torch.arange(-capacity, 1, device=device), counts))


def create_compression_mask(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache: Cache | None = None,
    layer_idx: int | None = None,
    group_size: int | None = None,
    cu_seq_lens_q: torch.IntTensor | None = None,
    **kwargs,
) -> torch.Tensor:
    if cu_seq_lens_q is not None:
        group_size = config.get_text_config().index_group_size if group_size is None else group_size
        return _create_varlen_compression_mask(inputs_embeds, cu_seq_lens_q, group_size)

    batch_size, query_length = inputs_embeds.shape[:2]
    device = inputs_embeds.device

    q_offset = 0
    kv_length = query_length
    if cache is not None:
        if layer_idx is None:
            layer_idx = next(
                i
                for i, layer_type in enumerate(config.get_text_config().layer_types)
                if layer_type in ALL_COMPRESSED_CACHES
            )
        q_offset = cache.get_query_offset(layer_idx)
        q_offset = q_offset.to(device) if isinstance(q_offset, torch.Tensor) else q_offset
        kv_length, kv_offset = cache.get_mask_sizes(query_length, layer_idx)
        kv_length += kv_offset
        if layer_idx < len(cache.layers):
            kv_length = getattr(cache.layers[layer_idx], "max_compression_len", kv_length)

    positions = torch.arange(-kv_length, 1, device=device) + q_offset + query_length

    if attention_mask is None:
        return positions.expand(batch_size, -1).contiguous()

    prefix = F.pad(attention_mask.to(device=device).cumsum(-1, dtype=torch.long), (1, 0))
    return torch.where(positions < 0, positions, prefix.index_select(1, positions.clamp_min(0)))
