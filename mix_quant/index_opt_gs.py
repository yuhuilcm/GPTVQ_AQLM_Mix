import time

import torch


def _prep_cb_rows(packed, device):
    cb = packed.codebooks.to(device=device, dtype=torch.float32)
    rpg = packed.rows_per_group
    return [cb[j].repeat_interleave(rpg, dim=0) for j in range(cb.shape[0])]


def _eval_mses(Q, W, h_list):
    E = Q - W
    out = {}
    for name, Hm in h_list:
        num = (E @ Hm * E).sum().item()
        den = (W @ Hm * W).sum().item()
        out[name] = num / max(den, 1e-30)
    return out


@torch.no_grad()
def optimize_indices_gs(
    packed,
    W_orig,
    H_obj,
    device,
    sweeps: int = 8,
    damp_schedule=None,
    chunk_pairs: int = 32,
    shuffle: bool = True,
    seed: int = 0,
    eval_hessians: dict = None,
    log=print,
):
    """Exact per-pair Gauss-Seidel coordinate descent on tr((W-Q) H (W-Q)^T).

    C and S are never modified. At each pair position every row independently
    chooses the exact argmin over all K centroids given all other indices fixed,
    so the quadratic loss decreases monotonically without rejection/bisection.
    """
    t0 = time.time()
    dev = torch.device(device)
    cb_rows = _prep_cb_rows(packed, dev)
    sc = packed.scales.to(device=dev, dtype=torch.float32).half().float()
    W = W_orig.to(device=dev, dtype=torch.float32)
    H = H_obj.to(device=dev, dtype=torch.float32)

    R, C = W.shape
    D = packed.vq_dim
    cpg, bs = packed.columns_per_group, packed.scale_blocksize
    P_total = C // D
    K = cb_rows[0].shape[1]

    Q = packed.dequantize(device=dev, dtype=torch.float32).to(dev)
    idx = packed.indices.to(device=dev, dtype=torch.long).clone()

    h_list = [(k, v.to(device=dev, dtype=torch.float32)) for k, v in (eval_hessians or {}).items()]
    init_metrics = _eval_mses(Q, W, h_list) if h_list else {}
    init_loss = ((Q - W) @ H * (Q - W)).sum().item()
    log(f"    gs-opt init loss={init_loss:.6e} metrics={init_metrics}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    history = []

    for sw in range(sweeps):
        t_sw = time.time()
        if damp_schedule is not None and sw < len(damp_schedule):
            damp = damp_schedule[sw]
            mu = torch.mean(torch.diagonal(H)).clamp_min(1e-30) * damp if damp > 0 else 0.0
            H_step = H.clone()
            H_step.diagonal().add_(mu)
        else:
            H_step = H

        changed_cnt = torch.zeros((), dtype=torch.long, device=dev)
        win_p = min(P_total, 128)
        nwin = (P_total + win_p - 1) // win_p
        wperm = torch.randperm(nwin, generator=gen).tolist() if shuffle else list(range(nwin))

        E_full = Q - W
        for wi in wperm:
            p_start = wi * win_p
            p_end = min(P_total, p_start + win_p)
            c0w, c1w = p_start * D, p_end * D
            Gw = E_full @ H_step[:, c0w:c1w]
            Hs_w = H_step[c0w:c1w, c0w:c1w]
            cur_sb = -1
            q_cand = None
            for p in range(p_start, p_end):
                c0 = p * D
                c1 = c0 + D
                sb = c0 // bs
                if sb != cur_sb:
                    cur_sb = sb
                    j0 = c0 // cpg
                    s_p = sc[:, sb]
                    q_cand = cb_rows[j0] * s_p[:, None, None]
                q_old = Q[:, c0:c1]
                i_loc = c0 - c0w
                g0 = Gw[:, i_loc:i_loc + 1]
                g1 = Gw[:, i_loc + 1:i_loc + 2]

                h00 = H_step[c0, c0]
                h01 = H_step[c0, c0 + 1]
                h11 = H_step[c0 + 1, c0 + 1]
                d0 = q_cand[..., 0] - q_old[:, 0:1]
                d1 = q_cand[..., 1] - q_old[:, 1:2]
                dl = (
                    2.0 * (d0 * g0 + d1 * g1)
                    + h00 * d0.square()
                    + (2.0 * h01) * d0 * d1
                    + h11 * d1.square()
                )
                best_k = dl.argmin(dim=-1)
                best_dl = dl.gather(1, best_k.unsqueeze(1)).squeeze(1)
                apply_b = best_dl < 0
                new_q = q_cand.gather(1, best_k.view(R, 1, 1).expand(R, 1, D)).squeeze(1)
                dQ = (new_q - q_old) * apply_b.unsqueeze(1).to(q_old.dtype)
                Q[:, c0:c1].add_(dQ)
                idx[:, p] = torch.where(apply_b, best_k, idx[:, p])
                Gw.add_(dQ @ Hs_w[i_loc:i_loc + 2, :])
                E_full[:, c0:c1].add_(dQ)
                changed_cnt.add_(apply_b.sum())
        changed = int(changed_cnt.item())

        loss = ((Q - W) @ H * (Q - W)).sum().item()
        m = _eval_mses(Q, W, h_list) if h_list else {}
        info = dict(sweep=sw, loss=loss, changed=changed, metrics=m, sec=round(time.time() - t_sw, 2))
        history.append(info)
        log(f"    gs-opt sweep {sw}: loss={loss:.6e} changed={changed} metrics={m} {info['sec']}s")

    out = packed.clone()
    out.indices = idx.to("cpu", dtype=torch.uint8)
    return out, dict(init_loss=init_loss, init_metrics=init_metrics, history=history, seconds=round(time.time() - t0, 2))


@torch.no_grad()
def reindex_gptq_frozen_cs(
    packed,
    W_orig,
    H,
    device,
    percdamp: float = 0.01,
    blocksize: int = 128,
    metric_mode: str = "inv_d2",
    log=print,
):
    """Greedy GPTQ error-compensation pass with C and S completely frozen."""
    t0 = time.time()
    dev = torch.device(device)
    cb_rows = _prep_cb_rows(packed, dev)
    sc = packed.scales.to(device=dev, dtype=torch.float32).half().float()
    W = W_orig.to(device=dev, dtype=torch.float32).clone()

    R, C = W.shape
    D = packed.vq_dim
    cpg, bs = packed.columns_per_group, packed.scale_blocksize

    Hm = H.to(device=dev, dtype=torch.float32).clone()
    diag = torch.arange(C, device=dev)
    dead = torch.diagonal(Hm) == 0
    Hm[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diagonal(Hm))
    Hm[diag, diag] += damp
    Hinv = torch.linalg.cholesky(Hm)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    del Hm
    torch.cuda.empty_cache()

    Q = torch.zeros_like(W)
    indices = torch.empty((R, C // D), dtype=torch.uint8, device=dev)

    for i1 in range(0, C, blocksize):
        i2 = min(i1 + blocksize, C)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(0, count, D):
            c0 = i1 + i
            p = c0 // D
            j0 = c0 // cpg
            s_p = sc[:, c0 // bs]
            w = W1[:, i:i + D]
            q_cand = cb_rows[j0] * s_p[:, None, None]

            d = torch.diagonal(Hinv1)[i:i + D]
            if metric_mode == "inv_d2":
                wt = (1.0 / d.square()).view(1, 1, D)
            elif metric_mode == "inv_d":
                wt = (1.0 / d).view(1, 1, D)
            elif metric_mode == "none":
                wt = 1.0
            else:
                raise ValueError(metric_mode)

            diff = w.unsqueeze(1) - q_cand
            loss = (diff.square() * wt).sum(-1) if metric_mode != "none" else diff.square().sum(-1)
            best_k = loss.argmin(dim=-1)
            q = q_cand.gather(1, best_k.view(R, 1, 1).expand(R, 1, D)).squeeze(1)

            Q1[:, i:i + D] = q
            indices[:, p] = best_k.to(torch.uint8)

            err1 = (w - q) / d.unsqueeze(0)
            if i + D < count:
                update = (
                    err1[:, 0:1] * Hinv1[i, i + D:].unsqueeze(0)
                    + err1[:, 1:2] * Hinv1[i + 1, i + D:].unsqueeze(0)
                )
                W1[:, i + D:] -= update
            Err1[:, i:i + D] = err1

        if i2 < C:
            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    out = packed.clone()
    out.indices = indices.cpu()
    info = dict(seconds=round(time.time() - t0, 2))
    log(f"    frozen-CS GPTQ reindex done ({info['seconds']}s, metric={metric_mode})")
    return out, info
