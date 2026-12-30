# Hessian probe: compare R_jj / R_jj^2 importance concentration across models.
# Replicates the GPTVQ Hessian pipeline (input covariance + percdamp damping +
# Cholesky of inverse) for selected nn.Linear layers and reports concentration
# stats of alpha = 1/max(R_jj^2, eps) vs the original metric 1/R_jj.
import argparse
import json
import math
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import transformers

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gptvq"))
from datautils import get_loaders  # noqa: E402


def find_targets(model, layer_ids):
    """Map layer idx -> target module names (mlp gate + attn qkv/q proj)."""
    targets = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        parts = name.split(".")
        if "layers" not in parts:
            continue
        li = int(parts[parts.index("layers") + 1])
        if li not in layer_ids:
            continue
        if name.endswith("mlp.gate_proj"):
            targets.setdefault(li, []).append((name, "mlp"))
        elif name.endswith("linear_attn.in_proj_qkv"):
            targets.setdefault(li, []).append((name, "lin_attn"))
        elif name.endswith("self_attn.q_proj"):
            targets.setdefault(li, []).append((name, "attn"))
    return targets


def stats_of(vec, eps):
    v = vec.double()
    out = {
        "min": float(v.min()),
        "max": float(v.max()),
        "median": float(v.median()),
        "log10_range": float(torch.log10(v.max()) - torch.log10(v.min())),
    }
    a = 1.0 / torch.clamp(v, min=eps)
    s = a.sum()
    a_sorted = torch.sort(a, descending=True).values
    n = a.numel()
    cum = torch.cumsum(a_sorted, 0) / s
    k1 = max(1, n // 100)
    k01 = max(1, n // 1000)
    out.update(
        {
            "alpha_top1pct_mass": float(cum[k1 - 1]),
            "alpha_top0.1pct_mass": float(cum[k01 - 1]),
            "alpha_participation_ratio": float((s * s) / (a * a).sum() / n),
        }
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--layer-ids", default="0,15,32,47,63")
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=1e-12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    n_dev = torch.cuda.device_count()
    max_mem = {i: "20GiB" for i in range(n_dev)}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", max_memory=max_mem
    )
    model.seqlen = args.seqlen
    model.eval()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    layer_ids = sorted(int(x) for x in args.layer_ids.split(","))
    targets = find_targets(model, layer_ids)
    flat = [(li, n, g) for li, lst in sorted(targets.items()) for n, g in lst]
    print("probing:", len(flat), "linears")

    mods = dict(model.named_modules())
    Hbuf = {}

    def make_hook(name):
        def hook(mod, inp, out=None):
            x = inp[0]
            if isinstance(x, tuple):
                x = x[0]
            x = x.detach().reshape(-1, x.shape[-1]).float()
            h = (x.t() @ x).cpu()
            if name in Hbuf:
                Hbuf[name] += h
            else:
                Hbuf[name] = h

        return hook

    handles = [mods[n].register_forward_pre_hook(make_hook(n)) for _, n, _ in flat]

    dataloader, _ = get_loaders("wikitext2", nsamples=args.nsamples, seed=0, model=args.model, seqlen=args.seqlen)
    dev = next(model.parameters()).device
    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        model(batch.to(dev))
    for h in handles:
        h.remove()

    results = {}
    for li, name, grp in flat:
        H = Hbuf[name].cpu().float()
        n = H.shape[0]
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        damp = args.percdamp * torch.diag(H).mean().item()
        H.diagonal().add_(damp)
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        R = torch.linalg.cholesky(Hinv, upper=True)
        d = torch.diag(R)
        d2 = d * d
        r = {
            "group": grp,
            "in_features": n,
            "diagH_stats": stats_of(torch.diag(H).clamp(min=1e-30), 1e-30),
            "d2_Rjj2_stats": stats_of(d2, args.eps),
            "orig_metric_1_over_Rjj": stats_of(d.abs(), args.eps),
        }
        # alignment between rdiag2 alpha and true curvature diag(H)
        lg_a = torch.log10(1.0 / torch.clamp(d2, min=args.eps))
        lg_h = torch.log10(torch.diag(H).clamp(min=1e-30))
        c = torch.corrcoef(torch.stack([lg_a, lg_h]))[0, 1]
        r["corr_log_alpha_vs_log_diagH"] = float(c)
        results[name] = r
        st = r["d2_Rjj2_stats"]
        print(
            f"L{li:3} {grp:9} {n:6} | d2 log10_range={st['log10_range']:6.1f} "
            f"top1%={st['alpha_top1pct_mass']:.3f} top0.1%={st['alpha_top0.1pct_mass']:.3f} "
            f"PR={st['alpha_participation_ratio']:.4f} corr(alpha,dH)={float(c):.3f}"
        )

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
