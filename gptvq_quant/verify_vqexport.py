# Verify a vqexport dir reconstructs the dense fake-quant model bit-for-bit.
# For each quantized module: W = codebook[c//cpg, r//rpg, I[r, c//D], :] * scales[r, c//bs]
# reconstructed in float32 then cast to bf16 must equal the dense checkpoint weight.
# Usage: python verify_vqexport.py <vqexport_dir> <dense_model_dir>
import json
import sys

import torch
from safetensors import safe_open

VQEXPORT = sys.argv[1]
DENSE = sys.argv[2]

cfg = json.load(open(f"{VQEXPORT}/vq_config.json"))
modules = cfg["quantized_modules"]

vqs = safe_open(f"{VQEXPORT}/model.safetensors", framework="pt")

didx = json.load(open(f"{DENSE}/model.safetensors.index.json"))
dshards = {}


def load_dense(k):
    s = didx["weight_map"][k]
    if s not in dshards:
        dshards[s] = safe_open(f"{DENSE}/{s}", framework="pt")
    return dshards[s].get_tensor(k)


total = bitexact = 0
max_abs = 0.0
worst = None
with torch.no_grad():
    for name, meta in modules.items():
        key = name + ".weight"
        rows, cols = meta["out_features"], meta["in_features"]
        D = meta["vq_dim"]
        cpg, rpg = meta["columns_per_group"], meta["rows_per_group"]
        K = meta["n_centroids"]
        cb = vqs.get_tensor(name + ".vq_codebook")  # J x G x K x D float32
        idxp = vqs.get_tensor(name + ".vq_indices")  # uint8 packed or 1/byte
        J, G, _, _ = cb.shape
        P = cols // D
        if meta.get("index_pack_factor", 1) == 2:
            i0 = (idxp & 0xF).long()
            i1 = (idxp >> 4).long()
            I = torch.stack([i0, i1], dim=2).reshape(rows, P)
        else:
            I = idxp.long()
        assert I.shape == (rows, P) and int(I.max()) < K
        jj = torch.arange(P) // (cpg // D)
        gg = torch.arange(rows) // rpg
        keys = ((jj[None, :] * G + gg[:, None]) * K + I).reshape(-1)
        W = cb.reshape(J * G * K, D)[keys].reshape(rows, cols)
        bs = meta["scale_blocksize"]
        if bs != -1:
            s = vqs.get_tensor(name + ".vq_scales")  # rows x cols//bs float32
            W = W * s[:, torch.arange(cols) // bs]
        W = W.to(torch.bfloat16)

        Wd = load_dense(key)
        assert Wd.shape == (rows, cols), f"{key}: shape {Wd.shape} vs {(rows, cols)}"
        same = (W.view(torch.uint16) == Wd.view(torch.uint16)).sum().item()
        bitexact += same
        total += rows * cols
        d = (W.float() - Wd.float()).abs().max().item()
        if d > max_abs:
            max_abs = d
            worst = key

print(f"modules={len(modules)}  bitexact={bitexact}/{total} ({100*bitexact/total:.4f}%)")
print(f"max_abs_diff={max_abs:.6f}  worst={worst}")
print("VERIFY_PASS" if bitexact == total else "VERIFY_MISMATCH")
