import json
import time

import torch
from safetensors import safe_open

from main import _sample_forward_kwargs, get_inps
from src.modelutils import get_model
from src.qwen4_moe import get_qwen4_moe_language_model, get_qwen4_moe_target_names


def main():
    t0 = time.time()
    model = get_model("/data/models/Qwen4-35B-A3B", dtype="bfloat16", attn_implementation="eager")
    print(f"Model loaded in {time.time() - t0:.1f}s", flush=True)
    tm = get_qwen4_moe_language_model(model)
    print("layers:", len(tm.layers), "visual dropped:", model.model.visual is None)
    print("layer0 quant target Linear count:", len(get_qwen4_moe_target_names(tm.layers[0])))

    index = json.load(open("/data/models/Qwen4-35B-A3B/model.safetensors.index.json"))
    wm = index["weight_map"]
    k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    k_dn = "model.language_model.layers.0.mlp.experts.down_proj"
    with safe_open(f"/data/models/Qwen4-35B-A3B/{wm[k_gu]}", framework="pt") as fg, safe_open(
        f"/data/models/Qwen4-35B-A3B/{wm[k_dn]}", framework="pt"
    ) as fd:
        gu_slice = fg.get_tensor(k_gu)
        dn_slice = fd.get_tensor(k_dn)
        for e in [0, 7, 255]:
            assert torch.equal(tm.layers[0].mlp.experts.gate_up_proj[e].weight, gu_slice[e]), e
            assert torch.equal(tm.layers[0].mlp.experts.down_proj[e].weight, dn_slice[e]), e
        dev = torch.device("cuda:0")
        gu_gpu = gu_slice.to(dev)
        dn_gpu = dn_slice.to(dev)
        module = tm.layers[0].mlp.experts.to(dev)
        x = torch.randn(512, 2048, device=dev, dtype=torch.bfloat16)
        top_res = torch.topk(torch.randn(512, 256, device=dev), 8, dim=-1)
        idx_top = top_res.indices
        w_top = torch.softmax(top_res.values, dim=-1).to(torch.bfloat16)
        y_mod = module(x, idx_top, w_top)
        y_ref = torch.zeros_like(x)
        for e in range(256):
            tok, pos = torch.where(idx_top == e)
            if len(tok) == 0:
                continue
            g, u = torch.nn.functional.linear(x[tok], gu_gpu[e]).chunk(2, dim=-1)
            h = torch.nn.functional.silu(g) * u
            o = torch.nn.functional.linear(h, dn_gpu[e]) * w_top[tok, pos, None]
            y_ref.index_add_(0, tok, o)
        print(
            "Expert module forward max abs diff vs raw:",
            (y_mod - y_ref).abs().max().item(),
            "bitwise equal:",
            torch.equal(y_mod, y_ref),
            flush=True,
        )
        assert torch.equal(y_mod, y_ref)
        del gu_gpu, dn_gpu
        module.cpu()
        torch.cuda.empty_cache()

    data = torch.load("/data/yuhui/dataset/calibration/qwen4_wikitext2_n256_s2048.pt", weights_only=True)[:4]
    t1 = time.time()
    inps, fargs = get_inps(model, data, 2048, [dev], True)
    print(f"get_inps done in {time.time() - t1:.1f}s", flush=True)
    print("inps shapes:", [tuple(t.shape) for t in inps], inps[0].device, inps[0].is_pinned())
    assert tuple(inps[0].shape) == (4, 2048, 8192)
    for k, v in fargs.items():
        if isinstance(v, torch.Tensor):
            print("farg", k, tuple(v.shape), v.dtype, v.device)
        elif isinstance(v, tuple):
            print("farg", k, "tuple", [tuple(x.shape) for x in v])

    l1 = tm.layers[1]
    t2 = time.time()
    l1_gpu = l1.to(dev)
    ng_w = l1_gpu.ple.ple_embedding.ngram_embedding.weight
    print(
        f"PLE layer 1 moved to GPU in {time.time() - t2:.1f}s, ngram weight device={ng_w.device}, "
        f"other param device={next(l1_gpu.linear_attn.parameters()).device}",
        flush=True,
    )
    assert str(ng_w.device).startswith("cpu")
    torch.cuda.reset_peak_memory_stats()
    outs = torch.zeros(2, 2048, 8192, dtype=torch.bfloat16, device="cpu", pin_memory=True)
    for j in range(2):
        kw = _sample_forward_kwargs(fargs, j, dev)
        kw = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else tuple(x.to(dev) for x in v) if isinstance(v, tuple) else v)
            for k, v in kw.items()
        }
        o = l1_gpu(inps[0][j : j + 1].to(dev), **kw)
        assert torch.isfinite(o).all()
        outs[j] = o.cpu()
    print(f"PLE layer 1 forward OK, peak GPU mem = {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)
    l1.cpu()
    torch.cuda.empty_cache()
    print("ALL LOADING & FORWARD CHECKS PASSED")


if __name__ == "__main__":
    main()
