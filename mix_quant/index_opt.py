import time

import torch

from .packed import PackedVQWeight


def make_damped_hessian(H: torch.Tensor, damp_ratio: float) -> torch.Tensor:
    H = H.float()
    if damp_ratio <= 0:
        return H
    mu = torch.mean(torch.diag(H)).clamp_min(1e-30) * damp_ratio
    out = H.clone()
    out.diagonal().add_(mu)
    return out


@torch.no_grad()
def optimize_indices_hessian(
    packed: PackedVQWeight,
    W_orig: torch.Tensor,
    H_obj: torch.Tensor,
    device,
    sweeps: int = 4,
    chunk_pairs: int = 32,
    shuffle: bool = True,
    seed: int = 0,
    eval_hessians: dict = None,
    select_key: str = None,
    log=print,
):
    """Optimize discrete indices I only against tr((W-Q) H (W-Q)^T).

    Codebooks C and scales S are never modified. Candidate moves are proposed on
    blocks of pair positions and accepted only if the exact float64 quadratic loss
    does not increase (with recursive bisection down to single pairs).
    """
    t0 = time.time()
    dev = torch.device(device)
    cb = packed.codebooks.to(device=dev, dtype=torch.float32)
    sc = packed.scales.to(device=dev, dtype=torch.float32).half().float()
    W = W_orig.to(device=dev, dtype=torch.float32)
    H = H_obj.to(device=dev, dtype=torch.float32)
    idx = packed.indices.to(device=dev, dtype=torch.long).clone()

    R, C = W.shape
    D = packed.vq_dim
    rpg, cpg, bs = packed.rows_per_group, packed.columns_per_group, packed.scale_blocksize
    P_total = C // D
    assert R % rpg == 0 and (rpg * (R // rpg)) == R

    Q = packed.dequantize(device=dev, dtype=torch.float32).to(dev)
    Gmat = (Q - W) @ H

    h_eval_list = []
    if eval_hessians:
        h_eval_list = [(k, v.to(device=dev, dtype=torch.float32)) for k, v in eval_hessians.items()]
    den_cache = {}

    def rel_metrics():
        E = Q - W
        out = {}
        for name, Hm in h_eval_list:
            num = (E @ Hm * E).sum().item()
            if name not in den_cache:
                den_cache[name] = (W @ Hm * W).sum().item()
            out[name] = num / max(den_cache[name], 1e-30)
        return out

    init_metrics = rel_metrics()
    log(f"    idx-opt init metrics: {init_metrics}")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def propose(p0, p1):
        c0, c1 = D * p0, D * p1
        width_p = p1 - p0
        j0 = c0 // cpg
        if (c1 - 1) // cpg != j0:
            mid = ((c0 // cpg) + 1) * cpg // D
            return None, None, mid
        cb_j = cb[j0]  # [G_rows, K, D]
        G_rows = cb_j.shape[0]
        cb_rows = cb_j.unsqueeze(1).expand(G_rows, rpg, cb.shape[2], D).reshape(R, cb.shape[2], D)
        q_old = Q[:, c0:c1].view(R, width_p, D).transpose(0, 1)  # [P, R, D]
        sc_idx = torch.arange(c0, c1, D, device=dev) // bs
        s_pos = sc[:, sc_idx].t()  # [P, R]
        K = cb.shape[2]
        dl_full = torch.empty((width_p, R, K), dtype=torch.float64, device=dev)
        g_pair = Gmat[:, c0:c1].view(R, width_p, D).transpose(0, 1).double()
        ar_p = torch.arange(width_p, device=dev)
        h00 = H[ar_p * D + c0, ar_p * D + c0].double()
        h01 = H[ar_p * D + c0, ar_p * D + c0 + 1].double()
        h11 = H[ar_p * D + c0 + 1, ar_p * D + c0 + 1].double()
        for k0 in range(0, K, 16):
            k1 = min(K, k0 + 16)
            cand = cb_rows[:, k0:k1, :].unsqueeze(0) * s_pos.unsqueeze(-1).unsqueeze(-1)  # [P, R, kc, D]
            d0 = (cand[..., 0] - q_old[..., 0].unsqueeze(2)).double()
            d1 = (cand[..., 1] - q_old[..., 1].unsqueeze(2)).double()
            dl_full[:, :, k0:k1] = (
                2.0 * (d0 * g_pair[..., 0].unsqueeze(-1) + d1 * g_pair[..., 1].unsqueeze(-1))
                + h00.view(-1, 1, 1) * d0.square()
                + 2.0 * h01.view(-1, 1, 1) * d0 * d1
                + h11.view(-1, 1, 1) * d1.square()
            )
        best_k = dl_full.argmin(dim=-1)  # [P, R]
        rows_idx = torch.arange(R, device=dev).view(1, R).expand(width_p, R)
        flat_idx = (rows_idx * K + best_k).reshape(-1)
        vals = cb_rows.reshape(R * K, D)[flat_idx].view(width_p, R, D)
        new_q = vals * s_pos.unsqueeze(-1)
        dQ = (new_q - q_old).transpose(0, 1).contiguous().view(R, D * width_p)
        return best_k.t(), dQ, None

    def apply_range(p0, p1):
        nonlocal Gmat
        bk, dQ, split_at = propose(p0, p1)
        if bk is None:
            return apply_range(p0, split_at) + apply_range(split_at, p1)
        cs, ce = D * p0, D * p1
        dQd = dQ.double()
        dl_exact = (
            2.0 * (Gmat[:, cs:ce].double() * dQd).sum()
            + (dQd @ H[cs:ce, cs:ce].double() * dQd).sum()
        )
        if dl_exact.item() <= 0.0:
            Q[:, cs:ce].add_(dQ)
            idx[:, p0:p1].copy_(bk)
            Gmat.add_(dQ @ H[cs:ce, :])
            return 1
        if p1 - p0 == 1:
            return 0
        mid = (p0 + p1) // 2
        return apply_range(p0, mid) + apply_range(mid, p1)

    max_chunk = min(chunk_pairs, bs // D if bs > 0 else chunk_pairs, cpg // D)
    nblocks = (P_total + max_chunk - 1) // max_chunk
    stats = []
    best_sel = float("inf")
    best_idx_cpu = idx.to("cpu", dtype=torch.uint8).clone()
    best_sw = -1
    if select_key is not None and init_metrics.get(select_key, float("inf")) < best_sel:
        best_sel = init_metrics[select_key]
    for sw in range(sweeps):
        t_sw = time.time()
        bperm = torch.randperm(nblocks, generator=gen).tolist() if shuffle else list(range(nblocks))
        applied = sum(apply_range(bi * max_chunk, min(P_total, (bi + 1) * max_chunk)) for bi in bperm)
        Gmat = (Q - W) @ H
        m = rel_metrics()
        loss = ((Q - W) @ H * (Q - W)).sum().item()
        info = dict(sweep=sw, applied=applied, loss=loss, metrics=m, sec=round(time.time() - t_sw, 2))
        stats.append(info)
        log(f"    idx-opt sweep {sw}: applied={applied}, loss={loss:.6e}, metrics={m}, {time.time()-t_sw:.2f}s")
        if select_key is not None and m.get(select_key, float("inf")) < best_sel:
            best_sel = m[select_key]
            best_idx_cpu = idx.to("cpu", dtype=torch.uint8).clone()
            best_sw = sw

    out = packed.clone()
    out.indices = best_idx_cpu if select_key is not None else idx.to("cpu", dtype=torch.uint8)
    return out, dict(init=init_metrics, history=stats, best_sweep=best_sw, seconds=round(time.time() - t0, 2))
