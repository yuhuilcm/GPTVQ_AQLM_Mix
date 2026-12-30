# Dequantize a llm-compressor "pack-quantized" W4A16 model to plain BF16.
#
# Layout per quantized linear (base name B):
#   B.weight_packed      int32 [out, in//8]   8 x int4 per int32, little-endian nibbles
#                                              (nibble k = column 8*c+k, i.e. flat along in_features)
#   B.weight_zero_point  int32 [out//8, g]    8 OUTPUT ROWS per int32: element (R, c) packs
#                                              rows 8R..8R+7 of group c; nibble k = row 8R+k
#                                              (NOT flat like weight_packed — verified 100%
#                                              against per-(row,group) LS-optimal zp, rel_err 0.097)
#   B.weight_scale       [out, g] (bf16)
#   B.weight_shape       [out, in]
# Dequant: W[r, c] = (q[r, c] - z[r, c // g]) * scale[r, c // g]
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Usage: python dequant_awq.py <src_dir> <out_dir>
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "/data/models/quantized_models/awq/qwen3.8-27b-awq"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/data/heyingcai/gptvq-quant/quantized/qwen3.8-27b-awq-dequant"
os.makedirs(OUT, exist_ok=True)

idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
wm = idx["weight_map"]

SUFFIXES = (".weight_packed", ".weight_scale", ".weight_shape", ".weight_zero_point")
packed_bases = sorted({k[: -len(".weight_packed")] for k in wm if k.endswith(".weight_packed")})
plain = [
    k
    for k in wm
    if not k.endswith(SUFFIXES)
]
print(f"{len(packed_bases)} packed linears, {len(plain)} plain tensors", flush=True)

by_shard = {}
for k in wm:
    by_shard.setdefault(wm[k], []).append(k)

handles = {}
def tensor_from(shard, key):
    if shard not in handles:
        handles[shard] = safe_open(os.path.join(SRC, shard), framework="pt")
    return handles[shard].get_tensor(key)

tensors = {}
for shard in sorted(by_shard):
    with safe_open(os.path.join(SRC, shard), framework="pt") as f:
        for k in sorted(by_shard[shard]):
            if k.endswith(".weight_packed"):
                base = k[: -len(".weight_packed")]
                P = f.get_tensor(k)
                s_shard = wm[base + ".weight_scale"]
                S = tensor_from(s_shard, base + ".weight_scale").float()
                Z = tensor_from(wm[base + ".weight_zero_point"], base + ".weight_zero_point")
                shape = tensor_from(wm[base + ".weight_shape"], base + ".weight_shape")
                rows, cols = shape.tolist()
                gs = cols // S.shape[1]
                q = torch.stack([(P >> (4 * i)) & 0xF for i in range(8)], dim=2).reshape(rows, cols)
                z = (
                    torch.stack([(Z >> (4 * i)) & 0xF for i in range(8)], dim=2)
                    .permute(0, 2, 1)
                    .reshape(rows, -1)
                )
                W = (q.float() - z.float().repeat_interleave(gs, dim=1)) * S.repeat_interleave(
                    gs, dim=1
                )
                tensors[base + ".weight"] = W.to(torch.bfloat16).contiguous()
            elif k.endswith(SUFFIXES[1:]):
                continue
            else:
                tensors[k] = f.get_tensor(k)
    print(f"dequant {shard} done", flush=True)

# ---- write shards (~8GB each), then fix up names + index ----
MAXB = 8 << 30
shards, cur, curB = [], {}, 0
for k, v in tensors.items():
    cur[k] = v
    curB += v.numel() * v.element_size()
    if curB >= MAXB:
        shards.append((cur, curB))
        cur, curB = {}, 0
if cur:
    shards.append((cur, curB))

total_shards = len(shards)
outmap, total = {}, 0
for i, (d, b) in enumerate(shards, 1):
    fn = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
    for k in d:
        outmap[k] = fn
    save_file(d, os.path.join(OUT, fn), metadata={"format": "pt"})
    total += b
    print(f"wrote {fn} ({b / 1e9:.1f} GB)", flush=True)
json.dump(
    {"metadata": {"total_size": total}, "weight_map": outmap},
    open(os.path.join(OUT, "model.safetensors.index.json"), "w"),
    indent=1,
)

# ---- config without quantization_config + aux files ----
cfg = json.load(open(os.path.join(SRC, "config.json")))
cfg.pop("quantization_config", None)
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)
for f in [
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
]:
    p = os.path.join(SRC, f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, f))

print("DEQUANT_DONE ->", OUT)
