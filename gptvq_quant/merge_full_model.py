# Merge the GPTVQ-quantized language model back into the original Qwen3.8-27B
# (multimodal) checkpoint, producing a complete model with quantized LM weights
# and original vision tower / MTP.
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

ORIG = "/data/heyingcai/gptvq-quant/models/Qwen3.8-27B"
QUANT = "/data/heyingcai/gptvq-quant/quantized/qwen3.8-27b-gptvq"
OUT = "/data/heyingcai/gptvq-quant/quantized/qwen3.8-27b-gptvq-full"

os.makedirs(OUT, exist_ok=True)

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

orig_index = json.load(open(os.path.join(ORIG, "model.safetensors.index.json")))
quant_index = json.load(open(os.path.join(QUANT, "model.safetensors.index.json")))
quant_tensors = set(quant_index["weight_map"].keys())


def to_quant_key(orig_key):
    # The quantized checkpoint keeps the original key naming
    # (model.language_model.*, lm_head.weight); vision/mtp keys are absent.
    if orig_key.startswith("model.language_model.") or orig_key == "lm_head.weight":
        return orig_key
    return None


shard_keys = {}
for k, shard in orig_index["weight_map"].items():
    shard_keys.setdefault(shard, []).append(k)

new_index = {}
for shard, keys in sorted(shard_keys.items()):
    orig_f = safe_open(os.path.join(ORIG, shard), framework="pt")
    quant_files = {}
    tensors = {}
    n_quant = 0
    for k in keys:
        qk = to_quant_key(k)
        if qk is not None and qk in quant_tensors:
            qshard = quant_index["weight_map"][qk]
            if qshard not in quant_files:
                quant_files[qshard] = safe_open(os.path.join(QUANT, qshard), framework="pt")
            tensors[k] = quant_files[qshard].get_tensor(qk)
            n_quant += 1
        else:
            tensors[k] = orig_f.get_tensor(k)
        new_index[k] = shard
    save_file(tensors, os.path.join(OUT, shard), metadata={"format": "pt"})
    del orig_f, quant_files, tensors
    print(f"wrote {shard}: {len(keys)} tensors ({n_quant} quantized)")

json.dump({"metadata": orig_index.get("metadata", {}), "weight_map": new_index},
          open(os.path.join(OUT, "model.safetensors.index.json"), "w"), indent=2)
print("DONE ->", OUT)
