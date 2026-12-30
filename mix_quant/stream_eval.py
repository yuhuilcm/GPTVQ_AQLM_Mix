import torch
import torch.nn.functional as F


def get_text_model(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def _to_dev(v, dev):
    if torch.is_tensor(v):
        return v.to(dev)
    if isinstance(v, tuple):
        return tuple(_to_dev(x, dev) for x in v)
    if isinstance(v, list):
        return [_to_dev(x, dev) for x in v]
    return v


@torch.no_grad()
def layer_output_tensor(layer, x, kwargs):
    out = layer(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def stream_text_nll(model, ids_cpu, device, batch_size=1, lm_head_chunk=128):
    """Exact full-model NLL with all decoder layers streamed from CPU one at a time.

    Returns dict with mean_nll, ppl, and per-sequence mean NLL tensor on CPU.
    """
    from .layer_ops import build_kwargs_by_type

    dev = torch.device(device)
    text = get_text_model(model)
    layers = text.layers
    tcfg = text.config
    text.norm.to(dev)
    model.lm_head.to(dev)

    seq_nlls = []
    total_nll = 0.0
    total_tokens = 0

    for b0 in range(0, ids_cpu.shape[0], batch_size):
        batch_ids = ids_cpu[b0:b0 + batch_size]
        B, T = batch_ids.shape
        emb_cpu = text.embed_tokens(batch_ids)
        hidden = emb_cpu.to(dev)
        kwargs_by_type = build_kwargs_by_type(text, B, T, dev)

        for i in range(len(layers)):
            layer = layers[i].to(dev)
            out = layer(hidden, **kwargs_by_type[tcfg.layer_types[i]])
            hidden = out[0] if isinstance(out, tuple) else out
            layer.to("cpu")
            del out, layer

        hidden = text.norm(hidden)
        labels = batch_ids.to(dev)[:, 1:]
        for s in range(B):
            h_s = hidden[s:s+1, :-1, :]
            lab_s = labels[s:s+1]
            nll_sum = torch.zeros((), device=dev, dtype=torch.float64)
            npos = h_s.shape[1]
            for c0 in range(0, npos, lm_head_chunk):
                c1 = min(npos, c0 + lm_head_chunk)
                logits = model.lm_head(h_s[:, c0:c1, :]).float()
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab_s[:, c0:c1].reshape(-1), reduction="sum")
                nll_sum += nll.double()
            seq_mean_nll = (nll_sum / npos).item()
            seq_nlls.append(seq_mean_nll)
            total_nll += nll_sum.item()
            total_tokens += npos
        del hidden
        torch.cuda.empty_cache()

    text.norm.to("cpu")
    model.lm_head.to("cpu")
    torch.cuda.empty_cache()
    mean_nll = total_nll / max(1, total_tokens)
    import math
    return {
        "mean_nll": mean_nll,
        "ppl": math.exp(mean_nll),
        "per_seq_mean_nll": seq_nlls,
        "num_tokens": total_tokens,
    }
