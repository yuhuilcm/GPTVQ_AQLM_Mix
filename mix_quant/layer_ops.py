import torch


def build_kwargs_by_type(text, batch_size, seqlen, device):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        create_causal_mask,
        create_recurrent_attention_mask,
    )

    dev = torch.device(device)
    hidden = torch.zeros((batch_size, seqlen, text.config.hidden_size), dtype=torch.bfloat16, device=dev)
    position_ids = torch.arange(seqlen, device=dev).view(1, 1, -1).expand(4, batch_size, -1)
    text_position_ids = position_ids[0]
    mrope_position_ids = position_ids[1:]

    mask_kwargs = {
        "config": text.config,
        "inputs_embeds": hidden,
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": text_position_ids,
    }
    mapping = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    pos_emb = text.rotary_emb(hidden, mrope_position_ids)
    common = dict(
        position_embeddings=pos_emb,
        position_ids=text_position_ids,
        past_key_values=None,
        use_cache=False,
    )
    out = {}
    for ltype, mask in mapping.items():
        out[ltype] = dict(common, attention_mask=mask)
    return out


@torch.no_grad()
def forward_layer_batches(layer, inps_cpu, layer_kwargs, batch_size, device, store_out=True):
    outs_cpu = torch.empty_like(inps_cpu) if store_out else None
    n = inps_cpu.shape[0]
    assert n % batch_size == 0
    with torch.no_grad():
        for b0 in range(0, n, batch_size):
            xb = inps_cpu[b0:b0 + batch_size].to(device)
            out = layer(xb, **layer_kwargs)
            out = out[0] if isinstance(out, tuple) else out
            if store_out:
                outs_cpu[b0:b0 + batch_size].copy_(out.to(device="cpu", dtype=outs_cpu.dtype))
    return outs_cpu


def relative_l2_sq(diff_cpu, ref_cpu):
    d = diff_cpu.float()
    r = ref_cpu.float()
    return ((d * d).sum() / (r * r).sum().clamp_min(1e-30)).item()
