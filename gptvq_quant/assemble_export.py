# Assemble the final VQ export in the reference format:
#   config.json           (original composite config)
#   vq_config.json        (GPTVQ metadata + per-module params)
#   model.safetensors     (vq_codebook/vq_indices/vq_scales per quantized module
#                          + full-precision copies of all other tensors)
# Usage: python assemble_export.py <export_shards_dir> <out_dir>
import glob
import json
import os
import re
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file

ORIG = "/data/models/Qwen3.8-27B"
SHARDS = sys.argv[1] if len(sys.argv) > 1 else "/data/heyingcai/gptvq-quant/quantized/export_shards"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/data/heyingcai/gptvq-quant/quantized/qwen3.8-27b-gptvq-vqexport"

os.makedirs(OUT, exist_ok=True)

# ---- collect quantized-module tensors and metadata from export shards ----
vq_tensors = {}
quantized_modules = {}
metas = sorted(glob.glob(os.path.join(SHARDS, "layers_*.json")))
assert metas, f"no export shards found in {SHARDS}"
for mj in metas:
    layer = int(re.search(r"layers_(\d+)\.json", os.path.basename(mj)).group(1))
    with open(mj) as f:
        m = json.load(f)
    shard = os.path.join(SHARDS, "layers_%04d.safetensors" % layer)
    with safe_open(shard, framework="pt") as sf:
        for k in sf.keys():
            vq_tensors[k] = sf.get_tensor(k)
    for name, meta in m.items():
        quantized_modules[name] = meta

print(f"collected {len(vq_tensors)} vq tensors for {len(quantized_modules)} modules")

# ---- non-quantized tensors from the original checkpoint ----
orig_index = json.load(open(os.path.join(ORIG, "model.safetensors.index.json")))
orig_keys = list(orig_index["weight_map"].keys())
quantized_weight_keys = {name + ".weight" for name in quantized_modules}

out_tensors = dict(vq_tensors)
n_copied = 0
# group by shard for efficient reads
by_shard = {}
for k in orig_keys:
    if k in quantized_weight_keys:
        continue
    by_shard.setdefault(orig_index["weight_map"][k], []).append(k)
for shard, keys in sorted(by_shard.items()):
    with safe_open(os.path.join(ORIG, shard), framework="pt") as sf:
        for k in keys:
            out_tensors[k] = sf.get_tensor(k)
            n_copied += 1
print(f"copied {n_copied} full-precision tensors from original")

# ---- write model.safetensors (single shard) ----
save_file(out_tensors, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
total = sum(t.numel() * t.element_size() for t in out_tensors.values())
print(f"model.safetensors written: {total/1e9:.2f} GB")

# ---- aux files ----
for f in [
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
]:
    shutil.copy(os.path.join(ORIG, f), os.path.join(OUT, f))

# ---- vq_config.json ----
first = next(iter(quantized_modules.values()))
scale_bszs = {m["scale_blocksize"] for m in quantized_modules.values()}
global_bs = scale_bszs.pop() if len(scale_bszs) == 1 else None
recon_scaled = (
    "W[r, c:c+D] = codebook[c // cpg, r // rpg, I[r, c // D], :] * scales[r, c // scale_blocksize]"
)
recon_unscaled = "W[r, c:c+D] = codebook[c // cpg, r // rpg, I[r, c // D], :]"
ref = {
    "format_version": 1,
    "quant_method": "gptvq",
    "dtype": "bfloat16",
    "index_bits": first["index_bits"],
    "index_pack_factor": first.get("index_pack_factor", 1),
    "index_packing": (
        "consecutive indices along in_features, first index in lowest bits"
        if first["index_bits"] <= 4
        else "consecutive indices along in_features, one index per byte"
    ),
    "vq_dim": first["vq_dim"],
    "n_centroids": first["n_centroids"],
    "rows_per_group": 256,
    "columns_per_group": 256,
    "codebook_layout": "J x G x K x D (column group, row group, centroid, vq_dim), float32",
    "scale_layout": (
        "none (VQ scaling disabled, no vq_scales tensors)"
        if global_bs == -1
        else "out_features x (in_features // scale_blocksize), float32"
    ),
    "scale_blocksize": global_bs,
    "reconstruction": recon_unscaled if global_bs == -1 else recon_scaled,
    "codebook_bitwidth_note": "centroids are 8-bit symmetric-uniform quantized (per codebook), stored as float32",
    "tied_params": {},
    "quantized_modules": quantized_modules,
}
json.dump(ref, open(os.path.join(OUT, "vq_config.json"), "w"), indent=1)
print("vq_config.json written")
print("DONE ->", OUT)
