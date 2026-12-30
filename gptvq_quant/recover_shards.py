# Recover export codebooks from the fake-quant model weights.
#
# The rdiag2 run hit the M-step restart path in lut_m_step on ~every module,
# which left quantizer.all_centroids stale (pre-restart values) while the
# model weight was built from the refined clones. The exported codebooks are
# therefore stale; the indices/assignments are fine. For the no-scaling
# recipe (scale_blocksize == -1) the fake weight is exactly
# codebook[I], so each codebook entry can be recovered from any position
# that references it:
#     cb[j, g, k, :] = W_fake[r, 2p:2p+2]  for the first (r, p) with
#                      p // (cpg//D) == j, r // rpg == g, I[r, p] == k
# Rebuilding from the recovered codebook then matches W_fake bit for bit.
#
# Usage: python recover_shards.py <shards_dir> <fake_model_dir> <out_dir>
import glob
import json
import os
import re
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARDS = sys.argv[1]
FAKE = sys.argv[2]
OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)

dev = "cuda:0" if torch.cuda.is_available() else "cpu"

fidx = json.load(open(os.path.join(FAKE, "model.safetensors.index.json")))
fshards = {}


def load_fake(k):
    s = fidx["weight_map"][k]
    if s not in fshards:
        fshards[s] = safe_open(os.path.join(FAKE, s), framework="pt")
    return fshards[s].get_tensor(k)


metas = sorted(glob.glob(os.path.join(SHARDS, "layers_*.json")))
assert metas, f"no shards in {SHARDS}"
n_mod = 0
for mj in metas:
    layer = int(re.search(r"layers_(\d+)\.json", os.path.basename(mj)).group(1))
    with open(mj) as f:
        mods = json.load(f)
    shard = os.path.join(SHARDS, "layers_%04d.safetensors" % layer)
    out_tensors = {}
    with safe_open(shard, framework="pt") as sf:
        for name, meta in mods.items():
            key = name
            cb = sf.get_tensor(key + ".vq_codebook").to(dev)
            idxp = sf.get_tensor(key + ".vq_indices").to(dev)
            assert meta["scale_blocksize"] == -1, f"{name}: scaled module not supported"
            rows, cols = meta["out_features"], meta["in_features"]
            D, cpg, rpg = meta["vq_dim"], meta["columns_per_group"], meta["rows_per_group"]
            J, G, K, _ = cb.shape
            P = cols // D
            assert J * cpg == cols and G * rpg == rows and (cpg // D) * J == P
            i0 = (idxp & 0xF).long()
            i1 = (idxp >> 4).long()
            I = torch.stack([i0, i1], dim=2).reshape(rows, P)
            jj = torch.arange(P, device=dev) // (cpg // D)
            gg = torch.arange(rows, device=dev) // rpg
            # composite key must linearize in the same (j-major) order as
            # codebook.view(J*G*K, D): L = (j * G + g) * K + k
            keys = ((jj[None, :] * G + gg[:, None]) * K + I).reshape(-1)
            pos = torch.arange(rows * P, device=dev)
            first = torch.full((J * G * K,), 2**62, dtype=torch.long, device=dev)
            first.scatter_reduce_(0, keys, pos, reduce="amin")
            has = first < 2**62
            W = load_fake(name + ".weight").to(dev).float()
            Wp = W.view(rows * P, D)
            cb_true = cb.clone()
            cb_true.view(J * G * K, D)[has] = Wp[first[has]]
            out_tensors[key + ".vq_codebook"] = cb_true.cpu()
            out_tensors[key + ".vq_indices"] = idxp.cpu()
            if key + ".vq_scales" in sf.keys():
                out_tensors[key + ".vq_scales"] = sf.get_tensor(key + ".vq_scales")
            n_mod += 1
    save_file(out_tensors, os.path.join(OUT, "layers_%04d.safetensors" % layer), metadata={"format": "pt"})
    with open(os.path.join(OUT, "layers_%04d.json" % layer), "w") as f:
        json.dump(mods, f)
    print(f"recovered layer {layer} ({len(mods)} modules)", flush=True)

print(f"RECOVERY_DONE modules={n_mod} -> {OUT}")
