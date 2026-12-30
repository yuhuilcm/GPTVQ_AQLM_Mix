import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

ORIG = "/data/models/Qwen3.8-27B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--final-dir", required=True)
    ap.add_argument("--expected-layers", type=int, default=64)
    ap.add_argument("--orig", default=ORIG)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    shard_dir = work_dir / "v1_shards"
    v1_dir = work_dir / "v1_full"
    final_dir = Path(args.final_dir)
    v1_dir.mkdir(parents=True, exist_ok=True)
    final_dir.parent.mkdir(parents=True, exist_ok=True)

    vq_tensors = {}
    quantized_modules = {}
    for i in range(args.expected_layers):
        mj = shard_dir / f"layers_{i:04d}.json"
        ms = shard_dir / f"layers_{i:04d}.safetensors"
        assert mj.exists() and ms.exists(), f"missing shard for layer {i}"
        m = json.loads(mj.read_text())
        with safe_open(str(ms), framework="pt") as sf:
            for k in sf.keys():
                vq_tensors[k] = sf.get_tensor(k)
        for name, meta in m.items():
            quantized_modules[name] = meta

    print(f"Collected {len(vq_tensors)} vq tensors across {len(quantized_modules)} modules", flush=True)
    expected_modules = 48 * 8 + 16 * 7
    assert len(quantized_modules) == expected_modules, f"expected {expected_modules} modules, got {len(quantized_modules)}"

    orig_index = json.loads(Path(f"{args.orig}/model.safetensors.index.json").read_text())
    orig_keys = list(orig_index["weight_map"].keys())
    quantized_weight_keys = {name + ".weight" for name in quantized_modules}
    out_tensors = dict(vq_tensors)
    by_shard = {}
    n_copy = 0
    for k in orig_keys:
        if k in quantized_weight_keys:
            continue
        by_shard.setdefault(orig_index["weight_map"][k], []).append(k)
    for shard, keys in sorted(by_shard.items()):
        with safe_open(f"{args.orig}/{shard}", framework="pt") as sf:
            for k in keys:
                out_tensors[k] = sf.get_tensor(k)
                n_copy += 1
    print(f"Copied {n_copy} non-quantized tensors; saving v1 model.safetensors ...", flush=True)

    save_file(out_tensors, str(v1_dir / "model.safetensors"), metadata={"format": "pt"})
    del out_tensors, vq_tensors

    scale_bszs = {m["scale_blocksize"] for m in quantized_modules.values()}
    global_bs = scale_bszs.pop() if len(scale_bszs) == 1 else -1
    first = next(iter(quantized_modules.values()))
    ref = {
        "format_version": 1,
        "quant_method": "gptvq",
        "dtype": "bfloat16",
        "index_bits": first["index_bits"],
        "index_pack_factor": first["index_pack_factor"],
        "index_packing": "consecutive indices along in_features, one index per byte" if first["index_bits"] > 4 else "nibble packed",
        "vq_dim": first["vq_dim"],
        "n_centroids": first["n_centroids"],
        "rows_per_group": first["rows_per_group"],
        "columns_per_group": first["columns_per_group"],
        "codebook_layout": "J x G x K x D (column group, row group, centroid, vq_dim), float32",
        "scale_layout": "out_features x (in_features // scale_blocksize), float32",
        "scale_blocksize": global_bs,
        "reconstruction": "W[r, c:c+D] = codebook[c // cpg, r // rpg, I[r, c // D], :] * scales[r, c // scale_blocksize]",
        "codebook_bitwidth_note": "centroids are 8-bit symmetric-uniform quantized (per codebook), stored as float32",
        "tied_params": {},
        "quantized_modules": quantized_modules,
    }
    (v1_dir / "vq_config.json").write_text(json.dumps(ref, indent=1))

    aux_files = [
        "config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt", "preprocessor_config.json",
        "video_preprocessor_config.json", "configuration.json",
    ]
    for f in aux_files:
        src = Path(args.orig) / f
        if src.exists():
            shutil.copy(src, v1_dir / f)

    compress_py = Path(__file__).resolve().parents[1] / "gptvq_quant" / "compress_export.py"
    if not compress_py.exists():
        compress_py = Path("/data/yuhui/soft/gptvq_quant_code_20261125/compress_export.py")
    assert compress_py.exists(), f"compress_export.py not found at {compress_py}"
    print(f"Running compress_export.py -> {final_dir} ...", flush=True)
    subprocess.run([sys.executable, str(compress_py), str(v1_dir), str(final_dir)], check=True)

    v2_cfg = json.loads((final_dir / "vq_config.json").read_text())
    assert v2_cfg["format_version"] == 2 and v2_cfg["index_pack_factor"] == 4
    assert len(v2_cfg["quantized_modules"]) == expected_modules
    print(f"FINAL_EXPORT_READY {final_dir}", flush=True)


if __name__ == "__main__":
    main()
