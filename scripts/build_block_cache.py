import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant.layer_ops import forward_layer_batches
from scripts.run_full_quantization import get_text, log_print
from scripts.run_paired_quant import move_kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-free-gib", type=float, default=6.0)
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datautils import get_loaders

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = cache_dir / "cache.log"
    dev = torch.device(args.device)
    free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30
    assert free_gib >= args.min_free_gib, f"free mem {free_gib:.2f} < {args.min_free_gib}"

    trainloader, _ = get_loaders("wikitext2", nsamples=args.n_train, seed=args.seed, model=args.model_path, seqlen=2048)
    valloader_all, _ = get_loaders(
        "wikitext2", nsamples=args.n_train + args.n_val + 8, seed=args.seed + 1000, model=args.model_path, seqlen=2048
    )
    train_ids = torch.cat([b[0] for b in trainloader], dim=0).contiguous()
    train_set = {t.numpy().tobytes() for t in train_ids}
    val_list = []
    for b in valloader_all:
        t = b[0]
        if t.numpy().tobytes() not in train_set:
            val_list.append(t)
        if len(val_list) == args.n_val:
            break
    val_ids = torch.cat(val_list, dim=0).contiguous()

    log_print(log_path, f"Loading BF16 model on CPU. n_train={args.n_train} n_val={args.n_val}")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layers = text.layers
    ltypes = list(text.config.layer_types)
    hidden = model.config.hidden_size

    # Capture official layer kwargs at layer 0
    kw_holder = {}
    class Catcher(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, inp, **kwargs):
            kw_holder["kwargs"] = kwargs
            raise ValueError

    orig0 = layers[0]
    layers[0] = Catcher(orig0).to(dev)
    text.embed_tokens.to(dev)
    try:
        model(train_ids[0].unsqueeze(0).to(dev))
    except ValueError:
        pass
    layers[0] = orig0.cpu()
    layer_kwargs_cpu = {
        k: (tuple(t.cpu() for t in v) if isinstance(v, tuple) and v and torch.is_tensor(v[0])
            else (v.cpu() if torch.is_tensor(v) else v))
        for k, v in kw_holder["kwargs"].items()
    }
    torch.save({"layer_kwargs": layer_kwargs_cpu, "train_ids": train_ids, "val_ids": val_ids}, cache_dir / "meta.pt")

    n_tot = args.n_train + args.n_val
    all_ids = torch.cat([train_ids, val_ids], dim=0)
    X = torch.cat([text.embed_tokens(all_ids[i:i+4].to(dev)).cpu() for i in range(0, n_tot, 4)], dim=0)
    text.embed_tokens = text.embed_tokens.cpu()
    torch.cuda.empty_cache()

    lkw_bs1 = move_kwargs(layer_kwargs_cpu, dev)
    for li in range(len(layers)):
        t0 = time.time()
        out_path = cache_dir / f"layers_{li:04d}.safetensors"
        layer = layers[li].to(dev)
        lt = ltypes[li]
        # Build proper kwargs for each batch size used below (bs=1 exact)
        with torch.no_grad():
            Y = torch.empty_like(X)
            for j in range(n_tot):
                o = layer(X[j].unsqueeze(0).to(dev), **lkw_bs1)
                o = o[0] if isinstance(o, tuple) else o
                Y[j] = o[0].cpu()
        layer.to("cpu")
        torch.cuda.empty_cache()

        tensors = {
            "X_tr": X[:args.n_train].contiguous(),
            "Y_tr": Y[:args.n_train].contiguous(),
            "X_val": X[args.n_train:].contiguous(),
            "Y_val": Y[args.n_train:].contiguous(),
        }
        save_file(tensors, str(out_path), metadata={"format": "pt"})
        X = Y
        log_print(log_path, f"Layer {li} ({lt}) cached in {time.time()-t0:.1f}s")

    log_print(log_path, "Block teacher cache complete.")


if __name__ == "__main__":
    main()
