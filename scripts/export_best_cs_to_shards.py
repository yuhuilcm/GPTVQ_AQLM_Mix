import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mix_quant.block_refine import load_packed_for_layer
from mix_quant.e2e_refine import quantize_cb_int8_tensor
from mix_quant.packed import PackedVQWeight
from scripts.run_full_quantization import packed_to_export, save_atomic_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-shards", required=True)
    ap.add_argument("--cs-pt", required=True)
    ap.add_argument("--out-shards", required=True)
    ap.add_argument("--layers", default="", help="Optional comma list, e.g. 0,1,2; default all 64")
    args = ap.parse_args()

    cs = torch.load(args.cs_pt, map_location="cpu", weights_only=False)
    out = Path(args.out_shards)
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",") if x != ""] if args.layers else list(range(64))

    for li in layers:
        pm = load_packed_for_layer(args.base_shards, li)
        export_tensors, export_metas = {}, {}
        for short, p in pm.items():
            ck = f"{li}|{short}"
            if ck in cs:
                c_val, ls_val = cs[ck]
                cbs = quantize_cb_int8_tensor(c_val.float().cpu()).to(torch.float32)
                s = ls_val.float().exp().half().float().cpu()
                p = PackedVQWeight(cbs, p.indices, s, p.rows_per_group, p.columns_per_group, p.scale_blocksize, p.vq_dim)
            tensors, meta, key = packed_to_export(li, short, p)
            export_tensors.update(tensors)
            export_metas[key] = meta
        shard_path = out / f"layers_{li:04d}.safetensors"
        meta_path = out / f"layers_{li:04d}.json"
        save_atomic_bytes(shard_path, lambda fp, d=export_tensors: save_file(d, str(fp), metadata={"format": "pt"}))
        save_atomic_bytes(meta_path, lambda fp, m=export_metas: Path(fp).write_text(json.dumps(m, indent=1)))
    print(f"Exported {len(layers)} layers to {out}")


if __name__ == "__main__":
    main()
