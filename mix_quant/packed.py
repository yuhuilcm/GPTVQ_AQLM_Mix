from dataclasses import dataclass, asdict
from typing import Optional

import torch

from vq_quant import quantize_centroids, get_assignments


@dataclass
class PackedVQWeight:
    codebooks: torch.Tensor  # [J, G, K, D] float32 on CPU
    indices: torch.Tensor  # [R, C // D] uint8 on CPU
    scales: torch.Tensor  # [R, C // bs] float32 on CPU (values representable in FP16)
    rows_per_group: int
    columns_per_group: int
    scale_blocksize: int
    vq_dim: int = 2

    @property
    def out_features(self):
        return self.indices.shape[0]

    @property
    def in_features(self):
        return self.indices.shape[1] * self.vq_dim

    @property
    def index_bits(self):
        return (self.codebooks.shape[2] - 1).bit_length()

    @property
    def n_centroids(self):
        return self.codebooks.shape[2]

    def clone(self):
        return PackedVQWeight(
            self.codebooks.detach().clone(),
            self.indices.detach().clone(),
            self.scales.detach().clone(),
            self.rows_per_group,
            self.columns_per_group,
            self.scale_blocksize,
            self.vq_dim,
        )

    def meta(self):
        d = asdict(self)
        d.pop("codebooks")
        d.pop("indices")
        d.pop("scales")
        d.update(
            in_features=self.in_features,
            out_features=self.out_features,
            index_bits=self.index_bits,
            n_centroids=self.n_centroids,
        )
        return d

    @classmethod
    def from_gptq(cls, g, quantize_cb_bitwidth: Optional[int] = 8):
        q = g.quantizer
        w = g.layer.weight
        rows, cols = w.shape
        d = q.vq_dim
        bs = q.vq_scaling_blocksize
        cbs = torch.stack([c.detach().float() for c in q.all_centroids], dim=0).cpu()
        if quantize_cb_bitwidth is not None:
            # quantize_centroids works along dim=1 of [..., K*D]
            for j in range(cbs.shape[0]):
                c = cbs[j].clone()
                quantize_centroids(c, quantize_cb_bitwidth, per_codebook=True)
                cbs[j] = c
        J, G, K, _ = cbs.shape
        rpg = rows // G
        assert rows % G == 0 and cols % J == 0
        cpg = cols // J
        P = cpg // d
        for j in range(J):
            assert len(g.assignments[j]) == P, (j, len(g.assignments[j]), P)

        indices = torch.empty((rows, cols // d), dtype=torch.uint8)
        for j in range(J):
            a = torch.stack([t.detach().cpu() for t in g.assignments[j]], dim=-1)
            assert a.shape == (G, rpg, P), (j, a.shape, (G, rpg, P))
            indices[:, j * P : (j + 1) * P] = a.reshape(rows, P).to(torch.uint8)

        if g.vq_scales is not None:
            scales = g.vq_scales.detach()[:, ::bs].float().half().float().cpu()
        else:
            scales = torch.ones((rows, 1), dtype=torch.float32)
            bs = 0

        return cls(cbs, indices, scales, rpg, cpg, bs, d)

    def dequantize(self, device="cpu", dtype=torch.bfloat16, use_fp16_scales=True):
        cb = self.codebooks.to(device=device, dtype=torch.float32)
        idx = self.indices.to(device=device)
        sc = self.scales.to(device=device, dtype=torch.float32)
        if use_fp16_scales and self.scale_blocksize > 0:
            sc = sc.half().float()

        R, C, D = self.out_features, self.in_features, self.vq_dim
        J, G, K, _ = cb.shape
        rpg, cpg, bs = self.rows_per_group, self.columns_per_group, self.scale_blocksize
        P = cpg // D
        assert R % G == 0 and C % cpg == 0
        assert self.scale_blocksize == 0 or cpg % bs == 0

        ar = torch.arange(G, device=device).view(G, 1, 1)
        out = []
        for j in range(J):
            ix = idx[:, j * P : (j + 1) * P].long().view(G, rpg, P)
            vals = cb[j][ar, ix]  # [G, rpg, P, D]
            vals = vals.reshape(R, cpg)
            if self.scale_blocksize > 0:
                s = sc[:, (j * cpg) // bs : ((j + 1) * cpg) // bs]
                vals = vals * s.repeat_interleave(bs, dim=1)
            out.append(vals)
        w = torch.cat(out, dim=1)
        assert w.shape == (R, C)
        return w.to(dtype)

    def with_codebooks_scales(self, codebooks, scales, quantize_cb_bitwidth=8):
        cbs = torch.stack([c.detach().float().cpu() for c in codebooks], dim=0)
        if quantize_cb_bitwidth is not None:
            for j in range(cbs.shape[0]):
                quantize_centroids(cbs[j], quantize_cb_bitwidth, per_codebook=True)
        s = scales.detach().float().half().float().cpu()
        return PackedVQWeight(
            cbs,
            self.indices.clone(),
            s,
            self.rows_per_group,
            self.columns_per_group,
            self.scale_blocksize,
            self.vq_dim,
        )


def assign_indices_scaled(
    packed: PackedVQWeight,
    W_orig: torch.Tensor,
    H_diag: torch.Tensor,
    device,
):
    """Per-pair nearest-centroid reindexing minimizing ||W - Q_new||^2_{diag(H)}.

    Computed directly in weight space (W_c - s_{row, c/bs} * C_k)^2 * H_cc so each
    row's scale is applied exactly without requiring group-shared scale weights.
    """
    R, C = W_orig.shape
    D, cpg, bs = packed.vq_dim, packed.columns_per_group, packed.scale_blocksize
    assert bs % D == 0
    J = C // cpg
    G = R // packed.rows_per_group
    rpg = packed.rows_per_group
    P = cpg // D
    K = packed.n_centroids

    cb = packed.codebooks.to(device=device, dtype=torch.float32)
    s_full = packed.scales.to(device=device, dtype=torch.float32).half().float().repeat_interleave(bs, dim=1)
    Wf = W_orig.to(device=device, dtype=torch.float32)
    h = H_diag.to(device=device, dtype=torch.float32)

    new_idx = torch.empty((R, C // D), dtype=torch.uint8, device=device)
    for j in range(J):
        sl = slice(j * cpg, (j + 1) * cpg)
        W_j = Wf[:, sl].view(G, rpg, P, D)
        s_j = s_full[:, sl].view(G, rpg, P, D)
        h_j = h[sl].view(P, D)
        out_j = torch.empty((G, rpg, P), dtype=torch.long, device=device)
        for g0 in range(0, G, 32):
            g1 = min(G, g0 + 32)
            for p0 in range(0, P, 32):
                p1 = min(P, p0 + 32)
                cand = (
                    s_j[g0:g1, :, p0:p1, 0].unsqueeze(-1).unsqueeze(-1)
                    * cb[j, :, :, :][g0:g1].view(g1 - g0, 1, 1, K, D)
                )
                target = W_j[g0:g1, :, p0:p1, :].unsqueeze(3)
                hw = h_j[p0:p1].view(1, 1, p1 - p0, 1, D)
                dist = ((target - cand).square() * hw).sum(-1)
                out_j[g0:g1, :, p0:p1] = dist.argmin(-1)
        new_idx[:, j * P : (j + 1) * P] = out_j.reshape(R, P).to(torch.uint8)
    out = packed.clone()
    out.indices = new_idx.to("cpu")
    return out
