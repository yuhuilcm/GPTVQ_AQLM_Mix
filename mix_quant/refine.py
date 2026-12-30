import math
import time

import torch
from torch import nn

from vq_quant import quantize_centroids
from .packed import PackedVQWeight, assign_indices_scaled


def quad_rel_mse(W_q: torch.Tensor, W_ref: torch.Tensor, H: torch.Tensor):
    E = (W_q - W_ref).float()
    num = (E @ H * E).sum()
    den = (W_ref.float() @ H * W_ref.float()).sum().clamp_min(1e-30)
    return (num / den).item()


def _reconstruct_fp32(codebooks, indices, scales, meta):
    R, C = indices.shape[0], indices.shape[1] * meta["D"]
    J = len(codebooks)
    G = codebooks[0].shape[0]
    rpg, cpg, bs, D = meta["rpg"], meta["cpg"], meta["bs"], meta["D"]
    P = cpg // D
    ar = torch.arange(G, device=indices.device).view(G, 1, 1)
    out = []
    for j in range(J):
        ix = indices[:, j * P : (j + 1) * P].long().view(G, rpg, P)
        vals = codebooks[j][ar, ix].reshape(R, cpg)
        s = scales[:, (j * cpg) // bs : ((j + 1) * cpg) // bs]
        out.append(vals * s.repeat_interleave(bs, dim=1))
    return torch.cat(out, dim=1)


def refine_codebooks_scales(
    packed: PackedVQWeight,
    W_orig: torch.Tensor,
    H_train: torch.Tensor,
    H_sel: torch.Tensor,
    device,
    steps: int = 16,
    lr_c: float = 0.004,
    lr_s: float = 0.02,
    eval_every: int = 4,
    max_log_scale_delta: float = 0.35,
    quantize_cb_bitwidth: int = 8,
    cosine: bool = False,
    lr_min_ratio: float = 0.05,
    log=print,
):
    """Frozen-index joint refinement of codebooks and per-block scales.

    Selection uses export-rounded tensors (INT8 per-codebook codebooks and FP16
    scales) on H_sel (disjoint from reported validation Hessians).
    """
    t0 = time.time()
    R, C = packed.out_features, packed.in_features
    J, G, K, D = packed.codebooks.shape
    cpg, bs = packed.columns_per_group, packed.scale_blocksize
    meta = dict(rpg=packed.rows_per_group, cpg=cpg, bs=bs, D=D)

    W_ref = W_orig.to(device=device, dtype=torch.float32)
    Ht = H_train.to(device=device, dtype=torch.float32)
    Hs = H_sel.to(device=device, dtype=torch.float32)

    idx_gpu = packed.indices.to(device=device, dtype=torch.long)
    cb_params = [nn.Parameter(packed.codebooks[j].to(device=device, dtype=torch.float32).clone()) for j in range(J)]
    s_init = packed.scales.to(device=device, dtype=torch.float32).clone()
    ds = nn.Parameter(torch.zeros_like(s_init))

    den_t = ((W_ref @ Ht) * W_ref).sum().clamp_min(1e-30)
    den_s = ((W_ref @ Hs) * W_ref).sum().clamp_min(1e-30)

    def eval_exported():
        with torch.no_grad():
            cbs = [c.detach().clone() for c in cb_params]
            if quantize_cb_bitwidth is not None:
                for c in cbs:
                    quantize_centroids(c, quantize_cb_bitwidth, per_codebook=True)
            s = (s_init * torch.exp(ds)).half().float()
            Q = _reconstruct_fp32(cbs, idx_gpu, s, meta)
            Et = Q - W_ref
            lt = ((Et @ Ht * Et).sum() / den_t).item()
            Es = Q - W_ref
            ls = ((Es @ Hs * Es).sum() / den_s).item()
            del Q, Et, Es
            return lt, ls

    best = None

    def consider(step):
        nonlocal best
        lt, ls = eval_exported()
        if best is None or ls < best[0]:
            with torch.no_grad():
                cbs = []
                for c in cb_params:
                    cc = c.detach().clone()
                    if quantize_cb_bitwidth is not None:
                        quantize_centroids(cc, quantize_cb_bitwidth, per_codebook=True)
                    cbs.append(cc.detach().cpu())
                s = (s_init * torch.exp(ds)).detach().half().float().cpu()
                best = (ls, lt, step, cbs, s)
        log(f"    refine step={step:3d} train_rel={lt:.6e} sel_rel={ls:.6e} best_sel={best[0]:.6e} t={time.time()-t0:.1f}s")

    opt = torch.optim.Adam([{"params": cb_params, "lr": lr_c}, {"params": [ds], "lr": lr_s}])
    sched = None
    if cosine:
        for g in opt.param_groups:
            g["eta_min"] = g["lr"] * lr_min_ratio
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    norm = ((W_ref @ Ht) * W_ref).sum().clamp_min(1e-30).detach()
    consider(0)
    init_ls = best[0]
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        s = s_init * torch.exp(ds)
        Q = _reconstruct_fp32(cb_params, idx_gpu, s, meta)
        E = Q - W_ref
        loss = (E @ Ht * E).sum() / norm
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        with torch.no_grad():
            ds.clamp_(-max_log_scale_delta, max_log_scale_delta)
        if step % eval_every == 0 or step == steps:
            consider(step)

    _, _, best_step, best_cbs, best_s = best
    refined = PackedVQWeight(
        torch.stack(best_cbs, dim=0),
        packed.indices.clone(),
        best_s,
        packed.rows_per_group,
        packed.columns_per_group,
        packed.scale_blocksize,
        packed.vq_dim,
    )
    info = {
        "best_step": best_step,
        "init_sel_rel_mse": init_ls,
        "best_train_rel_mse": best[1],
        "best_sel_rel_mse": best[0],
        "refine_seconds": time.time() - t0,
    }
    del cb_params, ds, opt, Ht, Hs, W_ref, idx_gpu
    torch.cuda.empty_cache()
    return refined, info
