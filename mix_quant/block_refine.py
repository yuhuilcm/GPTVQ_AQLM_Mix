import math
import time
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from vq_quant import quantize_centroids
from .packed import PackedVQWeight


def ste_quant_cb(C: torch.Tensor, bitwidth: int = 8) -> torch.Tensor:
    # Matches quantize_centroids on [J, G, K, D] called per j with per_codebook=True.
    orig_shape = C.shape
    flat = C.reshape(-1, orig_shape[-2] * orig_shape[-1])
    imin, imax = -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1
    qmax = torch.max(flat.min(dim=1)[0].abs(), flat.max(dim=1)[0]).unsqueeze(1).clamp_min(1e-30)
    scale = qmax / imax
    q = torch.clamp(torch.round(flat / scale), imin, imax) * scale
    q = q.reshape(orig_shape)
    return C + (q - C).detach()


class DequantVQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, C, log_s, flat_idx, R, bs, D):
        vals = C.reshape(-1, D)[flat_idx]
        Cw = (flat_idx.numel() // R) * D
        s = log_s.exp().half().float()
        W = (vals.reshape(R, Cw // bs, bs // D, D) * s[:, :, None, None]).reshape(R, Cw)
        ctx.save_for_backward(C, log_s, flat_idx)
        ctx.R, ctx.bs, ctx.D, ctx.Cw = R, bs, D, Cw
        return W.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, dW):
        C, log_s, flat_idx = ctx.saved_tensors
        R, bs, D, Cw = ctx.R, ctx.bs, ctx.D, ctx.Cw
        s = log_s.exp().half().float()
        dWf = dW.float()
        dC_val = (dWf.reshape(R, Cw // bs, bs // D, D) * s[:, :, None, None]).reshape(-1, D)
        C_flat_grad = torch.zeros((C.reshape(-1, D).shape[0], D), device=C.device, dtype=torch.float32)
        C_flat_grad.index_add_(0, flat_idx, dC_val)
        dC = C_flat_grad.reshape_as(C)
        vals = C.reshape(-1, D)[flat_idx].reshape(R, Cw // bs, bs // D, D)
        Wf = (vals * s[:, :, None, None]).reshape(R, Cw)
        dlog_s = (dWf * Wf).reshape(R, Cw // bs, bs).sum(-1)
        return dC, dlog_s, None, None, None, None


class VQLinearWrapper(nn.Module):
    def __init__(self, packed: PackedVQWeight, device, quant_cb_ste: bool = True):
        super().__init__()
        R, Cw, D, bs = packed.out_features, packed.in_features, packed.vq_dim, packed.scale_blocksize
        J, G, K, _ = packed.codebooks.shape
        rpg, cpg = packed.rows_per_group, packed.columns_per_group
        P = cpg // D
        self.out_features, self.in_features = R, Cw
        self.J, self.G, self.K, self.D = J, G, K, D
        self.rpg, self.cpg, self.bs = rpg, cpg, bs
        self.quant_cb_ste = quant_cb_ste

        C_init = packed.codebooks.to(device=device, dtype=torch.float32).clone()
        s_init = packed.scales.to(device=device, dtype=torch.float32).half().float()
        self.C_param = nn.Parameter(C_init)
        self.log_s = nn.Parameter(s_init.clamp_min(1e-30).log())
        self.register_buffer("log_s_init", self.log_s.detach().clone(), persistent=False)
        self.indices_cpu = packed.indices.detach().cpu().to(torch.uint8).clone()

        js = torch.arange(Cw // D, device=device) // P
        gs = torch.arange(R, device=device) // rpg
        flat_idx = ((js[None, :] * G + gs[:, None]) * K + self.indices_cpu.long().to(device)).reshape(-1).contiguous()
        self.register_buffer("flat_idx", flat_idx, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C_use = ste_quant_cb(self.C_param, 8) if self.quant_cb_ste else self.C_param
        W = DequantVQ.apply(C_use, self.log_s, self.flat_idx, self.out_features, self.bs, self.D)
        return F.linear(x, W, None)

    @torch.no_grad()
    def set_max_log_s_delta(self, max_delta: float):
        self.log_s.clamp_(self.log_s_init - max_delta, self.log_s_init + max_delta)

    def to_packed(self) -> PackedVQWeight:
        with torch.no_grad():
            cbs = self.C_param.detach().float().cpu().clone()
            for j in range(self.J):
                quantize_centroids(cbs[j], 8, per_codebook=True)
            s = self.log_s.detach().exp().half().float().cpu()
        return PackedVQWeight(
            cbs, self.indices_cpu.clone(), s,
            self.rpg, self.cpg, self.bs, self.D,
        )


def replace_layer_linears(layer, packed_by_name: dict, device) -> dict:
    """Replace each named nn.Linear inside layer with VQLinearWrapper. Returns wrappers dict and restore info."""
    wrappers = {}
    originals = {}
    for name, packed in packed_by_name.items():
        parts = name.split(".")
        parent = layer
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        orig = getattr(parent, attr)
        assert isinstance(orig, nn.Linear), f"{name} is not nn.Linear: {type(orig)}"
        assert orig.bias is None, f"{name} has bias; wrapper currently assumes bias-free"
        w = VQLinearWrapper(packed, device=device).to(device)
        setattr(parent, attr, w)
        wrappers[name] = w
        originals[name] = (parent, attr, orig.to("cpu"))
    return wrappers, originals


def restore_layer_linears(originals: dict):
    for _name, (parent, attr, orig) in originals.items():
        setattr(parent, attr, orig)


def load_packed_for_layer(shard_dir, layer_idx: int) -> dict:
    import json
    from pathlib import Path
    from safetensors import safe_open

    shard_dir = Path(shard_dir)
    meta = json.loads((shard_dir / f"layers_{layer_idx:04d}.json").read_text())
    packed_by_key = {}
    with safe_open(str(shard_dir / f"layers_{layer_idx:04d}.safetensors"), framework="pt") as f:
        for key, m in meta.items():
            cb = f.get_tensor(key + ".vq_codebook")
            ix = f.get_tensor(key + ".vq_indices")
            sc = f.get_tensor(key + ".vq_scales")
            # key = model.language_model.layers.{i}.{name}
            short = key.split(f"layers.{layer_idx}.", 1)[1]
            packed_by_key[short] = PackedVQWeight(
                cb, ix, sc,
                m["rows_per_group"], m["columns_per_group"], m["scale_blocksize"], m["vq_dim"],
            )
    return packed_by_key


def move_kwargs(kwargs, dev):
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(dev)
        elif isinstance(v, tuple) and v and all(isinstance(t, torch.Tensor) for t in v):
            out[k] = tuple(t.to(dev) for t in v)
        elif isinstance(v, list) and v and all(isinstance(t, torch.Tensor) for t in v):
            out[k] = [t.to(dev) for t in v]
        else:
            out[k] = v
    return out


def block_nmse(layer, X_cpu, Y_cpu, layer_kwargs, device, micro_bs: int = 2):
    n = X_cpu.shape[0]
    err_sum, ref_sum = 0.0, 0.0
    lkw = move_kwargs(layer_kwargs, device)
    with torch.no_grad():
        for b0 in range(0, n, micro_bs):
            xb = X_cpu[b0:b0 + micro_bs].to(device)
            yb = Y_cpu[b0:b0 + micro_bs].to(device)
            out = layer(xb, **lkw)
            out = out[0] if isinstance(out, tuple) else out
            outf = out.float()
            yf = yb.float()
            err_sum += (outf - yf).square().sum().item()
            ref_sum += yf.square().sum().item()
    return err_sum / max(ref_sum, 1e-30)


def refine_block(
    layer,
    packed_by_name: dict,
    train_xy: tuple,
    val_xy: tuple,
    layer_kwargs,
    device,
    steps: int = 100,
    lr_c: float = 0.001,
    lr_s: float = 0.003,
    micro_bs: int = 1,
    grad_accum: int = 1,
    eval_every: int = 10,
    max_log_s_delta: float = 0.5,
    cosine: bool = True,
    lr_min_ratio: float = 0.05,
    seed: int = 0,
    log=print,
):
    device = torch.device(device)
    torch.cuda.reset_peak_memory_stats(device)
    X_tr, Y_tr = train_xy
    X_va, Y_va = val_xy
    layer.to(device)
    wrappers, originals = replace_layer_linears(layer, packed_by_name, device)
    # Original BF16 linear weights are no longer referenced inside layer; free from layer's submodule dict
    for name, w in wrappers.items():
        pass

    init_val = block_nmse(layer, X_va, Y_va, layer_kwargs, device, micro_bs=max(1, micro_bs))
    init_tr = block_nmse(layer, X_tr[:min(len(X_tr), 16)], Y_tr[:min(len(Y_tr), 16)], layer_kwargs, device, micro_bs=max(1, micro_bs))
    log(f"  block start val_nmse={init_val:.6e} train16_nmse={init_tr:.6e}")

    best_val = init_val
    best_state = {
        name: (w.C_param.detach().cpu().clone(), w.log_s.detach().cpu().clone())
        for name, w in wrappers.items()
    }

    params_c = [w.C_param for w in wrappers.values()]
    params_ls = [w.log_s for w in wrappers.values()]
    opt = torch.optim.Adam([{"params": params_c, "lr": lr_c}, {"params": params_ls, "lr": lr_s}], weight_decay=0.0)
    sched = None
    if cosine:
        def _lam(s):
            prog = min(1.0, s / max(1, steps))
            return lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lam)

    n_tr = X_tr.shape[0]
    gen = torch.Generator().manual_seed(seed)
    lkw = move_kwargs(layer_kwargs, device)
    t0 = time.time()
    best_step = 0
    perm = torch.randperm(n_tr, generator=gen)
    cursor = 0

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ga in range(max(1, grad_accum)):
            if cursor + micro_bs > n_tr:
                perm = torch.randperm(n_tr, generator=gen)
                cursor = 0
            idx_b = perm[cursor:cursor + micro_bs]
            cursor += micro_bs
            xb = X_tr[idx_b].to(device)
            yb = Y_tr[idx_b].to(device)
            out = layer(xb, **lkw)
            out = out[0] if isinstance(out, tuple) else out
            diff = out.float() - yb.float()
            loss = (diff.square().sum() / yb.float().square().sum().clamp_min(1e-30)) / max(1, grad_accum)
            loss.backward()
            loss_val += float(loss.item())
        opt.step()
        with torch.no_grad():
            for w in wrappers.values():
                w.set_max_log_s_delta(max_log_s_delta)
        if sched is not None:
            sched.step()

        if step % eval_every == 0 or step == steps:
            v = block_nmse(layer, X_va, Y_va, layer_kwargs, device, micro_bs=max(1, micro_bs))
            t_sec = time.time() - t0
            log(f"  step {step:4d} train_loss={loss_val:.6e} val_nmse={v:.6e} (best {best_val:.6e}) t={t_sec:.1f}s")
            if v < best_val:
                best_val = v
                best_step = step
                best_state = {
                    name: (w.C_param.detach().cpu().clone(), w.log_s.detach().cpu().clone())
                    for name, w in wrappers.items()
                }

    # Restore best master weights, export rounded PackedVQWeight
    refined_packed = {}
    with torch.no_grad():
        for name, w in wrappers.items():
            c_best, ls_best = best_state[name]
            w.C_param.copy_(c_best.to(device))
            w.log_s.copy_(ls_best.to(device))
            refined_packed[name] = w.to_packed()

    final_val = block_nmse(layer, X_va, Y_va, layer_kwargs, device, micro_bs=max(1, micro_bs))
    restore_layer_linears(originals)
    layer.to("cpu")
    torch.cuda.empty_cache()

    info = {
        "init_val_nmse": init_val,
        "final_val_nmse": final_val,
        "best_val_nmse": best_val,
        "best_step": best_step,
        "val_rel_improve_pct": (init_val - final_val) / init_val * 100.0,
        "peak_mem_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "seconds": time.time() - t0,
    }
    log(f"  block done: val_nmse {init_val:.6e} -> {final_val:.6e} ({info['val_rel_improve_pct']:+.2f}%), best_step={best_step}, peak={info['peak_mem_gib']:.2f}GiB, {info['seconds']:.1f}s")
    return refined_packed, info
