# Compress a vqexport dir into the packed storage format (format_version 2):
#   * 6-bit indices: 4 consecutive indices (along in_features) packed into 3 bytes:
#       byte0 = i0[5:0] | i1[1:0]<<6
#       byte1 = i1[5:2] | i2[3:0]<<4
#       byte2 = i2[5:4] | i3[5:0]<<2
#     (index_bits<=4 keeps the existing 2-per-byte nibble packing; 8-bit stays 1/byte)
#   * codebook: int8 levels + per-(column_group,row_group) fp32 scale
#       codebook[j,g,k,d] = vq_codebook_q[j,g,k,d].float() * vq_cb_scales[j,g]
#     (bit-exact: centroids were stored as clip(round(c/s))*s, s = maxabs/127)
#   * scales: fp32 -> fp16 (upcast to fp32 before multiply; only lossy step)
# Usage: python compress_export.py <in_vqexport_dir> <out_dir>
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

IN = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

cfg = json.load(open(f"{IN}/vq_config.json"))
modules = cfg["quantized_modules"]
sf_in = safe_open(f"{IN}/model.safetensors", framework="pt")

out = {}
n_packed = n_cb8 = 0
for name, meta in modules.items():
    rows, cols = meta["out_features"], meta["in_features"]
    D, K = meta["vq_dim"], meta["n_centroids"]
    P = cols // D
    cb = sf_in.get_tensor(name + ".vq_codebook")  # J x G x K x D f32
    J, G, _, _ = cb.shape
    idxp = sf_in.get_tensor(name + ".vq_indices")  # uint8

    # ---- indices ----
    bits = meta["index_bits"]
    if bits <= 4:
        i0 = (idxp & 0xF).long()
        i1 = (idxp >> 4).long()
        I = torch.stack([i0, i1], dim=2).reshape(rows, P)
        pack_factor = meta.get("index_pack_factor", 2)
    else:
        I = idxp.long()
        pack_factor = 1
    assert I.shape == (rows, P) and int(I.max()) < K

    if bits == 6:
        assert P % 4 == 0
        i0, i1, i2, i3 = I[:, 0::4], I[:, 1::4], I[:, 2::4], I[:, 3::4]
        b0 = (i0 | (i1 << 6)).to(torch.uint8)
        b1 = ((i1 >> 2) | (i2 << 4)).to(torch.uint8)
        b2 = ((i2 >> 4) | (i3 << 2)).to(torch.uint8)
        idx_out = torch.stack([b0, b1, b2], dim=2).reshape(rows, P // 4 * 3).contiguous()
        pack_factor = 4
        n_packed += 1
    else:
        idx_out = idxp
    out[name + ".vq_indices"] = idx_out
    meta["index_pack_factor"] = pack_factor

    # ---- codebook -> int8 + per-(j,g) fp32 scale (assert bit-exact decode) ----
    # cb = clip(round(orig/s))*s with s = maxabs(orig)/127. q = round(cb/s') is
    # invariant for s' within a few ulp of s, but fl(q*s') == cb only for the
    # right s'. Search per-(j,g) ulp offsets around maxabs(cb)/127 until the
    # decode is bit-exact (s itself lies within ~2 ulp of that guess).
    flat = cb.view(J, G, K * D)
    m = flat.abs().amax(dim=2)  # J x G
    s0 = torch.where(m == 0, torch.ones_like(m), m / 127.0).reshape(J, G, 1, 1)
    q = torch.round(cb / s0)
    q = torch.where(cb == 0, torch.zeros_like(q), q)
    q = torch.clip(q, -128, 127)
    s = s0.clone()
    bad = (q * s != cb).view(J, G, -1).any(dim=2)  # J x G
    offsets = torch.zeros(J, G, dtype=torch.long)

    def step_ulp(s_, off):
        out = s_.clone()
        mm = off.abs()
        while int(mm.max()) > 0:
            pos = ((off > 0) & (mm > 0)).reshape(J, G, 1, 1)
            neg = ((off < 0) & (mm > 0)).reshape(J, G, 1, 1)
            up = torch.nextafter(out, torch.full_like(out, torch.inf))
            dn = torch.nextafter(out, torch.full_like(out, -torch.inf))
            out = torch.where(pos, up, torch.where(neg, dn, out))
            mm = mm - 1
        return out

    for d in [d_ for k_ in range(1, 17) for d_ in (k_, -k_)]:
        if not bool(bad.any()):
            break
        trial = step_ulp(s0, torch.where(bad, torch.full_like(offsets, d), offsets))
        ok = (q * trial == cb).view(J, G, -1).all(dim=2)
        take = ok & bad
        s = torch.where(take.reshape(J, G, 1, 1), trial, s)
        offsets = torch.where(take, torch.full_like(offsets, d), offsets)
        bad = bad & ~take
    assert not bool(bad.any()), f"{name}: no bit-exact int8 codebook encoding found"
    q = q.to(torch.int8)
    decoded = q.float() * s
    n_bad = int((decoded != cb).sum())  # value compare: -0.0 == +0.0
    n_zerosign = int(((decoded.view(torch.int32) != cb.view(torch.int32)) & (decoded == cb)).sum())
    assert n_bad == 0, f"{name}: int8 codebook roundtrip value mismatch ({n_bad} elems)"
    out[name + ".vq_codebook_q"] = q.contiguous()
    out[name + ".vq_cb_scales"] = s.reshape(J, G).contiguous()  # J x G f32
    n_cb8 += 1

    # ---- scales fp16 ----
    bs = meta["scale_blocksize"]
    if bs != -1:
        s = sf_in.get_tensor(name + ".vq_scales")  # rows x cols//bs f32
        out[name + ".vq_scales"] = s.to(torch.float16)

# ---- pass 2: copy non-quantized tensors verbatim ----
n_copy = 0
for k in sf_in.keys():
    if ".vq_" in k:
        continue
    out[k] = sf_in.get_tensor(k)
    n_copy += 1

save_file(out, f"{OUT}/model.safetensors", metadata={"format": "pt"})
total = sum(t.numel() * t.element_size() for t in out.values())
print(f"modules={len(modules)} (packed6={n_packed}, cb_int8={n_cb8}) fp_copied={n_copy}")
print(f"model.safetensors: {total/1e9:.2f} GB")

# ---- vq_config.json (format_version 2) ----
first = next(iter(modules.values()))
recon_scaled = (
    "W[r, c:c+D] = codebook[c // cpg, r // rpg, I[r, c // D], :] * scales[r, c // scale_blocksize]"
)
recon_unscaled = "W[r, c:c+D] = codebook[c // cpg, r // rpg, I[r, c // D], :]"
packing = {
    2: "consecutive indices along in_features, first index in lowest bits",
    4: ("4 consecutive 6-bit indices packed into 3 bytes along in_features; "
        "byte0 = i0[5:0] | i1[1:0]<<6; byte1 = i1[5:2] | i2[3:0]<<4; "
        "byte2 = i2[5:4] | i3[5:0]<<2; first index in lowest bits"),
    1: "consecutive indices along in_features, one index per byte",
}
ref = {
    "format_version": 2,
    "quant_method": "gptvq",
    "dtype": "bfloat16",
    "index_bits": first["index_bits"],
    "index_pack_factor": first["index_pack_factor"],
    "index_packing": packing[first["index_pack_factor"]],
    "vq_dim": first["vq_dim"],
    "n_centroids": first["n_centroids"],
    "rows_per_group": 16,
    "columns_per_group": 256,
    "codebook_layout": ("codebook[j,g,k,d] = vq_codebook_q[j,g,k,d].float() * vq_cb_scales[j,g]; "
                        "vq_codebook_q: J x G x K x D int8; vq_cb_scales: J x G fp32 "
                        "(per-(column group, row group) scale; centroids are 8-bit symmetric-uniform)"),
    "scale_layout": (
        "none (VQ scaling disabled, no vq_scales tensors)"
        if first["scale_blocksize"] == -1
        else "out_features x (in_features // scale_blocksize), float16 (upcast to float32 before multiply)"
    ),
    "scale_blocksize": first["scale_blocksize"],
    "reconstruction": recon_unscaled if first["scale_blocksize"] == -1 else recon_scaled,
    "tied_params": {},
    "quantized_modules": modules,
}
json.dump(ref, open(f"{OUT}/vq_config.json", "w"), indent=1)

for f in os.listdir(IN):
    if f in ("model.safetensors", "vq_config.json"):
        continue
    src = os.path.join(IN, f)
    if os.path.isfile(src):
        shutil.copy(src, os.path.join(OUT, f))
print("DONE ->", OUT)
