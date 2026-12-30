import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
smoke_dir = Path(sys.argv[1])
shard_dir = smoke_dir / "v1_shards"
metas = json.loads((shard_dir / "layers_0000.json").read_text())

v1 = smoke_dir / "v1_smoke"
v1.mkdir(parents=True, exist_ok=True)
tensors = {}
with safe_open(str(shard_dir / "layers_0000.safetensors"), framework="pt") as sf:
    for k in sf.keys():
        tensors[k] = sf.get_tensor(k)
tensors["model.language_model.norm.weight"] = torch.ones(5120, dtype=torch.bfloat16)
save_file(tensors, str(v1 / "model.safetensors"), metadata={"format": "pt"})

first = next(iter(metas.values()))
cfg = {
    "format_version": 1,
    "quant_method": "gptvq",
    "index_bits": first["index_bits"],
    "index_pack_factor": 1,
    "vq_dim": first["vq_dim"],
    "n_centroids": first["n_centroids"],
    "rows_per_group": first["rows_per_group"],
    "columns_per_group": first["columns_per_group"],
    "scale_blocksize": first["scale_blocksize"],
    "quantized_modules": metas,
}
(v1 / "vq_config.json").write_text(json.dumps(cfg, indent=1))
(v1 / "config.json").write_text(Path("/data/models/Qwen3.8-27B/config.json").read_text())

compress_py = ROOT / "gptvq_quant" / "compress_export.py"
if not compress_py.exists():
    compress_py = Path("/data/yuhui/soft/gptvq_quant_code_20261125/compress_export.py")
subprocess.run([sys.executable, str(compress_py), str(v1), str(smoke_dir / "v2_smoke")], check=True)

v2 = smoke_dir / "v2_smoke"
v2_metas = json.loads((v2 / "vq_config.json").read_text())["quantized_modules"]
with safe_open(str(v2 / "model.safetensors"), framework="pt") as sf:
    for name, meta in metas.items():
        rows, cols, D = meta["out_features"], meta["in_features"], meta["vq_dim"]
        P = cols // D
        idxp = sf.get_tensor(name + ".vq_indices")
        assert idxp.shape == (rows, P // 4 * 3) and v2_metas[name]["index_pack_factor"] == 4
        t = idxp.view(rows, P // 4, 3).long()
        b0, b1, b2 = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        I = torch.stack([b0 & 0x3F, (b0 >> 6) | ((b1 & 0xF) << 2), (b1 >> 4) | ((b2 & 0x3) << 4), b2 >> 2], dim=2).reshape(rows, P)
        orig_idx = tensors[name + ".vq_indices"].long()
        assert torch.equal(I, orig_idx), f"6-bit unpack mismatch for {name}"
        q = sf.get_tensor(name + ".vq_codebook_q")
        s = sf.get_tensor(name + ".vq_cb_scales")
        sc = sf.get_tensor(name + ".vq_scales")
        assert q.dtype == torch.int8 and sc.dtype == torch.float16
        cb_dec = q.float() * s.reshape(*s.shape, 1, 1)
        cb_ref = tensors[name + ".vq_codebook"]
        assert torch.equal(cb_dec, cb_ref), f"INT8 codebook bit-exact mismatch for {name}"

print("SMOKE_EXPORT_CHECK_PASSED", len(metas), "modules")
