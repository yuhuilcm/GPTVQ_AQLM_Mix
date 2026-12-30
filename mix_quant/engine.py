import copy
from dataclasses import dataclass, asdict, field
from typing import Optional

import torch
from torch import nn

from modelutils import find_layers
from gptq import GPTQ
from vq_quant import VQQuantizer

from .packed import PackedVQWeight, assign_indices_scaled
from .refine import refine_codebooks_scales, quad_rel_mse


@dataclass
class Recipe:
    name: str
    wbits: float = 3.0
    vq_dim: int = 2
    groupsize: int = 4096
    columns_per_group: int = 256
    scale_blocksize: int = 64
    scale_n_bits: int = 4
    scale_norm: str = "max"
    scale_domain: str = "log"
    codebook_bitwidth: Optional[int] = 8
    kmeans_iters: int = 100
    assignment_chunk_size: int = 8192
    kmeans_init_method: str = "mahalanobis"
    include_m_step: bool = True
    percdamp: float = 0.01
    blocksize: int = 128
    hessian_weighted_lookups: bool = True
    refine_steps: int = 0
    refine_lr_c: float = 0.004
    refine_lr_s: float = 0.02
    refine_cosine: bool = False
    refine_eval_every: int = 4
    reassign_rounds: int = 0
    keep_gptq_weight: bool = False
    index_opt_sweeps: int = 0
    index_opt_damp: float = 0.2
    index_opt_chunk_pairs: int = 32
    index_opt_agent_ratio: float = 0.0
    index_opt_method: str = "jacobi"
    gptq_comp_lookup: bool = False
    gptq_lookup_metric: str = "orig"

    def to_dict(self):
        return asdict(self)


def make_quantizer(recipe: Recipe):
    q = VQQuantizer(
        vq_dim=recipe.vq_dim,
        columns_per_group=recipe.columns_per_group,
        kmeans_init_method=recipe.kmeans_init_method,
        assignment_chunk_size=recipe.assignment_chunk_size,
        kmeans_iters=recipe.kmeans_iters,
        codebook_bitwidth=recipe.codebook_bitwidth,
        quantize_per_codebook=True,
        vq_scaling_blocksize=recipe.scale_blocksize,
        vq_scaling_norm=recipe.scale_norm,
        vq_scaling_n_bits=recipe.scale_n_bits,
        vq_scaling_domain=recipe.scale_domain,
        n_subsample=10000,
    )
    q.configure(recipe.wbits)
    return q


def run_gptq_object(g, H_sel_cpu, recipe: Recipe, device, log=print, H_agent_cpu=None):
    import time
    t0 = time.time()
    H_train_cpu = g.H.detach().cpu().clone()
    g.layer.to(device)
    g.H = g.H.to(device=device, dtype=torch.float32)
    orig_w_cpu = g.layer.weight.data.detach().float().cpu().clone()

    if recipe.gptq_comp_lookup or recipe.gptq_lookup_metric != "orig":
        from .gptq_vq_fix import run_vq_gptq_custom
        packed, cinfo = run_vq_gptq_custom(
            orig_w_cpu, H_train_cpu, recipe, device,
            comp_lookup=recipe.gptq_comp_lookup,
            metric_mode=recipe.gptq_lookup_metric,
            include_m_step=recipe.include_m_step,
            log=log,
        )
        torch.cuda.synchronize()
        t_gptq = cinfo["gptq_seconds"]
        g.H = None
        g.G = None
    else:
        g.fasterquant(
            blocksize=recipe.blocksize,
            percdamp=recipe.percdamp,
            groupsize=recipe.groupsize,
            actorder=False,
            static_groups=False,
            include_m_step=recipe.include_m_step,
            use_vq=True,
            svd_rank=None,
            hessian_weighted_lookups=recipe.hessian_weighted_lookups,
            only_init_kmeans=False,
        )
        torch.cuda.synchronize()
        t_gptq = time.time() - t0

        packed = PackedVQWeight.from_gptq(g, quantize_cb_bitwidth=recipe.codebook_bitwidth)
        g.free()
        g.G = None
    torch.cuda.empty_cache()

    total_t = t_gptq
    info = {"gptq_seconds": t_gptq}
    if recipe.index_opt_sweeps > 0:
        from .index_opt import optimize_indices_hessian, make_damped_hessian
        ti0 = time.time()
        ar = recipe.index_opt_agent_ratio
        if ar > 0 and H_agent_cpu is not None:
            H_base = (1.0 - ar) * H_train_cpu + ar * H_agent_cpu
        else:
            H_base = H_train_cpu
        H_obj = make_damped_hessian(H_base, recipe.index_opt_damp)
        if recipe.index_opt_method == "gs":
            from .index_opt_gs import optimize_indices_gs
            packed, iinfo = optimize_indices_gs(
                packed,
                orig_w_cpu,
                H_obj,
                device,
                sweeps=recipe.index_opt_sweeps,
                shuffle=True,
                seed=0,
                eval_hessians=None,
                log=log,
            )
        else:
            packed, iinfo = optimize_indices_hessian(
                packed,
                orig_w_cpu,
                H_obj,
                device,
                sweeps=recipe.index_opt_sweeps,
                chunk_pairs=recipe.index_opt_chunk_pairs,
                shuffle=True,
                seed=0,
                select_key=None,
                eval_hessians=None,
                log=log,
            )
        del H_obj
        torch.cuda.empty_cache()
        info["index_opt_seconds"] = time.time() - ti0
        info["index_opt_best_losses"] = [x["loss"] for x in iinfo["history"]]
        total_t = time.time() - t0
    if recipe.refine_steps > 0 or recipe.reassign_rounds > 0:
        packed, rinfo = refine_codebooks_scales(
            packed,
            orig_w_cpu,
            H_train_cpu,
            H_sel_cpu,
            device,
            steps=recipe.refine_steps,
            lr_c=recipe.refine_lr_c,
            lr_s=recipe.refine_lr_s,
            quantize_cb_bitwidth=recipe.codebook_bitwidth,
            cosine=recipe.refine_cosine,
            eval_every=recipe.refine_eval_every,
            log=log,
        )
        info.update(rinfo)
        for rr in range(recipe.reassign_rounds):
            cand = assign_indices_scaled(packed, orig_w_cpu, torch.diag(H_train_cpu), device)
            cand, _ = refine_codebooks_scales(
                cand,
                orig_w_cpu,
                H_train_cpu,
                H_sel_cpu,
                device,
                steps=max(4, recipe.refine_steps // 2),
                lr_c=recipe.refine_lr_c,
                lr_s=recipe.refine_lr_s,
                quantize_cb_bitwidth=recipe.codebook_bitwidth,
                log=log,
            )
            ref_dev = orig_w_cpu.to(device)
            hsel_dev = H_sel_cpu.to(device)
            sel_cur = quad_rel_mse(packed.dequantize(device, torch.float32), ref_dev, hsel_dev)
            sel_new = quad_rel_mse(cand.dequantize(device, torch.float32), ref_dev, hsel_dev)
            log(f"    reassign round {rr}: sel {sel_cur:.6e} -> {sel_new:.6e}")
            if sel_new < sel_cur:
                packed = cand
            del cand, ref_dev, hsel_dev
            torch.cuda.empty_cache()
        total_t = time.time() - t0

    info["total_quant_seconds"] = total_t
    w_dtype = g.layer.weight.dtype
    g.layer.weight.data = packed.dequantize(device=device, dtype=w_dtype).to(device)
    g.H = None
    H_train_cpu = None
    torch.cuda.empty_cache()
    return packed, orig_w_cpu, info


def quantize_linear_from_hessian(
    linear_module: nn.Module,
    H_train: torch.Tensor,
    H_sel: torch.Tensor,
    recipe: Recipe,
    device,
    log=print,
):
    linear_module.to(device)
    g = GPTQ(linear_module)
    g.quantizer = make_quantizer(recipe)
    g.H = H_train.to(device=device, dtype=torch.float32)
    g.nsamples = 1
    return run_gptq_object(g, H_sel.cpu(), recipe, device, log=log)
