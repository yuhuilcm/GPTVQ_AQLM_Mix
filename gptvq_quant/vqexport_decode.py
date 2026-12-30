# Decoder for vqexport format_version 2 (packed 6-bit indices, int8 codebook,
# fp16 scales). Two modes:
#   check:  python vqexport_decode.py <vqexport_dir> --check <old_dense_dir>
#           reconstruct every quantized module, bit-compare bf16 weights vs dense
#   write:  python vqexport_decode.py <vqexport_dir> --write <out_dense_dir>
#           write a full dense bf16 checkpoint (config/tokenizer copied along)
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

VQ = sys.argv[1]
mode = sys.argv[2]
ARG = sys.argv[3]

cfg = json.load(open(f"{VQ}/vq_config.json"))
modules = cfg["quantized_modules"]
assert cfg.get("format_version", 1) == 2, "this decoder expects format_version 2"
sf = safe_open(f"{VQ}/model.safetensors", framework="pt")


def reconstruct(name, meta):
    rows, cols = meta["out_features"], meta["in_features"]
    D, K = meta["vq_dim"], meta["n_centroids"]
    cpg, rpg = meta["columns_per_group"], meta["rows_per_group"]
    P = cols // D
    idxp = sf.get_tensor(name + ".vq_indices")
    pf = meta.get("index_pack_factor", 1)
    if pf == 4:  # 4x6bit -> 3 bytes
        t = idxp.view(rows, P // 4, 3).long()
        b0, b1, b2 = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        i0 = b0 & 0x3F
        i1 = (b0 >> 6) | ((b1 & 0xF) << 2)
        i2 = (b1 >> 4) | ((b2 & 0x3) << 4)
        i3 = b2 >> 2
        I = torch.stack([i0, i1, i2, i3], dim=2).reshape(rows, P)
    elif pf == 2:  # 2x4bit -> 1 byte
        i0 = (idxp & 0xF).long()
        i1 = (idxp >> 4).long()
        I = torch.stack([i0, i1], dim=2).reshape(rows, P)
    else:
        I = idxp.long()
    assert I.shape == (rows, P) and int(I.max()) < K, f"{name}: bad indices"

    q = sf.get_tensor(name + ".vq_codebook_q").float()  # J x G x K x D
    J, G, _, _ = q.shape
    s = sf.get_tensor(name + ".vq_cb_scales").reshape(J, G, 1, 1)
    cb = q * s  # f32, bit-exact vs original float32 codebook
    jj = torch.arange(P) // (cpg // D)
    gg = torch.arange(rows) // rpg
    keys = ((jj[None, :] * G + gg[:, None]) * K + I).reshape(-1)
    W = cb.reshape(J * G * K, D)[keys].reshape(rows, cols)
    bs = meta["scale_blocksize"]
    if bs != -1:
        sc = sf.get_tensor(name + ".vq_scales").float()  # fp16 -> f32
        W = W * sc[:, torch.arange(cols) // bs]
    return W.to(torch.bfloat16)


if mode == "--check":
    didx = json.load(open(f"{ARG}/model.safetensors.index.json"))
    dshards = {}

    def load_dense(k):
        s = didx["weight_map"][k]
        if s not in dshards:
            dshards[s] = safe_open(f"{ARG}/{s}", framework="pt")
        return dshards[s].get_tensor(k)

    total = bitexact = n_valdiff = 0
    n_zerosign = 0
    max_rel = 0.0
    with torch.no_grad():
        for name, meta in modules.items():
            W = reconstruct(name, meta)
            Wd = load_dense(name + ".weight")
            same = (W.view(torch.uint16) == Wd.view(torch.uint16)).sum().item()
            bitexact += same
            total += W.numel()
            vdiff = int((W != Wd).sum())  # value compare: counts fp16-scale diffs, not +-0
            n_valdiff += vdiff
            n_zerosign += (W.numel() - same) - vdiff
            if vdiff:
                d = ((W.float() - Wd.float()).abs() / Wd.float().abs().clamp_min(1e-6)).max().item()
                max_rel = max(max_rel, d)
    print(f"modules={len(modules)}  bitexact={bitexact}/{total} ({100*bitexact/total:.6f}%)")
    print(f"signed_zero_flips={n_zerosign}  value_diffs={n_valdiff} ({100*n_valdiff/total:.5f}%)  max_rel_diff={max_rel:.3e}")
    print("CHECK_EXACT" if n_valdiff == 0 and n_zerosign == 0 else
          ("CHECK_EXACT_UP_TO_SIGNED_ZERO" if n_valdiff == 0 else "CHECK_SCALE_FP16_DIFFS"))
elif mode == "--write":
    os.makedirs(ARG, exist_ok=True)
    out = {}
    with torch.no_grad():
        for name, meta in modules.items():
            out[name + ".weight"] = reconstruct(name, meta)
    n_copy = 0
    for k in sf.keys():
        if ".vq_" in k:
            continue
        out[k] = sf.get_tensor(k)
        n_copy += 1
    save_file(out, f"{ARG}/model.safetensors", metadata={"format": "pt"})
    for f in os.listdir(VQ):
        if f in ("model.safetensors", "vq_config.json"):
            continue
        src = os.path.join(VQ, f)
        if os.path.isfile(src) and not os.path.exists(os.path.join(ARG, f)):
            shutil.copy(src, os.path.join(ARG, f))
    print(f"dense written: {len(modules)} modules decoded, {n_copy} fp tensors copied -> {ARG}")
else:
    raise SystemExit(f"unknown mode {mode}")
