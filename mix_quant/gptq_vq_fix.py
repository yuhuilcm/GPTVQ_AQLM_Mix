import time
from types import SimpleNamespace

import torch

from gptq import GPTQ
from vq_quant import quantize_centroids

from mix_quant.engine import make_quantizer
from mix_quant.packed import PackedVQWeight


@torch.no_grad()
def run_vq_gptq_custom(
    W_orig_cpu: torch.Tensor,
    H_cpu: torch.Tensor,
    recipe,
    device,
    comp_lookup: bool = False,
    metric_mode: str = "orig",
    include_m_step: bool = True,
    log=print,
):
    """VQ-GPTQ with configurable lookup target and metric.

    comp_lookup=False + metric_mode='orig' replicates stock gptq.py behavior.
    comp_lookup=True performs nearest-centroid lookup on error-compensated w.
    metric_mode options: 'orig' (1/(s^2*d)), 'inv_d2' (1/d^2 in orig space),
    'inv_d' (1/d in orig space), 'none' (unweighted).
    """
    dev = torch.device(device)
    t0 = time.time()
    quantizer = make_quantizer(recipe)
    W = W_orig_cpu.to(device=dev, dtype=torch.float32).clone()
    R, C = W.shape
    D = quantizer.vq_dim
    bs = quantizer.vq_scaling_blocksize
    groupsize = quantizer.get_groupsize(W, recipe.groupsize)
    rpg_q = quantizer.rows_per_group
    G_q = quantizer.groups_per_column

    H = H_cpu.to(device=dev, dtype=torch.float32).clone()
    G_orig = H.clone()
    diag = torch.arange(C, device=dev)
    dead = torch.diagonal(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    damp = recipe.percdamp * torch.mean(torch.diagonal(H))
    H[diag, diag] += damp
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    del H
    torch.cuda.empty_cache()

    S = torch.ones_like(W)
    Q = torch.zeros_like(W)
    assignments_list = []

    cur_j = -1
    cb_rows_j = None
    for i1 in range(0, C, recipe.blocksize):
        i2 = min(i1 + recipe.blocksize, C)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        W1_start = W1.clone()
        _, S1 = quantizer.blockwise_normalize_data(
            W1, bs, quantizer.vq_scaling_norm, quantizer.vq_scaling_n_bits, quantizer.vq_scaling_domain
        )
        S[:, i1:i2] = S1
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        d_full = torch.diagonal(Hinv1)

        for i in range(0, count, D):
            c0 = i1 + i
            j_group = c0 // groupsize
            if j_group != cur_j:
                cur_j = j_group
                extra_args = {}
                if D > 1 and recipe.hessian_weighted_lookups:
                    extra_args["H_inv_diag"] = torch.diagonal(Hinv)[c0:c0 + groupsize]
                W_group = W[:, c0:c0 + groupsize]
                W_group_scaled, _ = quantizer.blockwise_normalize_data(
                    W_group, bs, quantizer.vq_scaling_norm, quantizer.vq_scaling_n_bits, quantizer.vq_scaling_domain
                )
                quantizer.find_params(W_group_scaled, weight=True, **extra_args)
                assignments_list.append([])
                cb_rows_j = quantizer.all_centroids[-1].detach().float().repeat_interleave(rpg_q, dim=0)

            s_pair = S1[:, i:i + D]
            d = d_full[i:i + D]
            w = W1[:, i:i + D]
            target = w if comp_lookup else W1_start[:, i:i + D]
            q_cand = cb_rows_j * s_pair.unsqueeze(1)

            if metric_mode == "orig":
                wt = 1.0 / (s_pair.square() * d.unsqueeze(0))
            elif metric_mode == "inv_d2":
                wt = (1.0 / d.square()).unsqueeze(0)
            elif metric_mode == "inv_d":
                wt = (1.0 / d).unsqueeze(0)
            elif metric_mode == "none":
                wt = None
            else:
                raise ValueError(metric_mode)

            diff = target.unsqueeze(1) - q_cand
            loss = (diff.square() * wt.unsqueeze(1)).sum(-1) if wt is not None else diff.square().sum(-1)
            best_k = loss.argmin(dim=-1)
            q = q_cand.gather(1, best_k.view(R, 1, 1).expand(R, 1, D)).squeeze(1)

            Q1[:, i:i + D] = q
            assignments_list[-1].append(best_k.view(G_q, rpg_q).long())

            err1 = (w - q) / d.unsqueeze(0)
            if i + D < count:
                update = (
                    err1[:, 0:1] * Hinv1[i, i + D:].unsqueeze(0)
                    + err1[:, 1:2] * Hinv1[i + 1, i + D:].unsqueeze(0)
                )
                W1[:, i + D:] -= update
            Err1[:, i:i + D] = err1

        Q[:, i1:i2] = Q1
        if i2 < C:
            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    t_gptq = time.time() - t0

    if include_m_step:
        shim = SimpleNamespace(
            layer=SimpleNamespace(weight=torch.nn.Parameter(W_orig_cpu.to(dev, dtype=torch.float32), requires_grad=False)),
            G=G_orig,
            assignments=assignments_list,
            tick=time.time(),
        )
        Q = GPTQ.lut_m_step(shim, Q, groupsize, quantizer, scale=S, svd_rank=None)

    cbs = torch.stack([c.detach().float().cpu() for c in quantizer.all_centroids], dim=0)
    if recipe.codebook_bitwidth is not None:
        for j in range(cbs.shape[0]):
            quantize_centroids(cbs[j], recipe.codebook_bitwidth, per_codebook=True)

    indices = torch.empty((R, C // D), dtype=torch.uint8)
    P = groupsize // D
    assert len(assignments_list) == cbs.shape[0], (len(assignments_list), cbs.shape[0])
    for j in range(cbs.shape[0]):
        a = torch.stack(assignments_list[j], dim=-1)
        assert a.shape == (G_q, rpg_q, P), (a.shape, (G_q, rpg_q, P))
        indices[:, j * P:(j + 1) * P] = a.reshape(R, P).to(torch.uint8)

    scales = S[:, ::bs].float().half().float().cpu()
    rpg = R // G_q
    packed = PackedVQWeight(cbs, indices, scales, rpg, groupsize, bs, D)
    info = dict(gptq_seconds=round(t_gptq, 2), total_seconds=round(time.time() - t0, 2))
    return packed, info
