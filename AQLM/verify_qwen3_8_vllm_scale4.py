"""vLLM AQLM scale4 (packed_format=aqlm-3x8-scale4-nibble-v1) 数值校验。

对照:
  - 压缩模型: /data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed
  - 稠密参考: /data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-dense-bf16
    (export_qwen3_8_dense.py 用 QuantizedWeight 自身反量化逻辑导出)

校验内容:
  1. nibble 解包: 索引范围 [0, 2**scale_nbits), gather 形状自洽
  2. Triton GEMV kernel (小 batch, decode 路径) vs F.linear(稠密 BF16)
  3. generic dequantize 路径 (大 batch, prefill 路径) vs F.linear(稠密 BF16)

用法:
  CUDA_VISIBLE_DEVICES=0 python verify_qwen3_8_vllm_scale4.py
"""
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(
    0,
    "/data/miniforge3/envs/yuhui_aqlm/lib/python3.12/site-packages/vllm/"
    "model_executor/layers/quantization",
)

from aqlm_dequant import (  # noqa: E402
    generic_dequantize_gemm,
    unpack_scale_indices,
)
from aqlm_triton import triton_matmul  # noqa: E402

PACKED = "/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed/model.safetensors"
DENSE = "/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-dense-bf16"

MODULES = [
    # (层号, vllm/HF 模块名) —— 覆盖 column/row parallel 与 GDN 融合投影,
    # down_proj 的 in_groups=2176 (非 2 的幂) 检验 mask 路径
    (0, "linear_attn.in_proj_qkv"),
    (3, "self_attn.q_proj"),
    (3, "self_attn.o_proj"),
    (3, "mlp.down_proj"),
]


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def main() -> None:
    assert torch.cuda.is_available()
    dev = torch.device("cuda")

    packed = safe_open(PACKED, framework="pt", device="cpu")
    dense_idx = __import__("json").load(
        open(f"{DENSE}/model.safetensors.index.json"))["weight_map"]
    dense_files = {}

    torch.manual_seed(0)

    for layer_index, name in MODULES:
        prefix = f"model.language_model.layers.{layer_index}.{name}"
        codes = packed.get_tensor(f"{prefix}.codes")
        codebooks = packed.get_tensor(f"{prefix}.codebooks")
        clusters = packed.get_tensor(f"{prefix}.scales_clusters")
        indices_packed = packed.get_tensor(f"{prefix}.scales_indices")
        out_features = codes.shape[0]
        in_features = codes.shape[1] * 8

        # ---- 1. nibble 解包范围与形状自洽 ----
        unpacked = unpack_scale_indices(indices_packed)
        n_clusters = clusters.shape[1]
        assert unpacked.shape == (out_features, codes.shape[1]), unpacked.shape
        assert int(unpacked.min()) >= 0 and int(unpacked.max()) < n_clusters, (
            f"{prefix}: scale 索引越界 [0, {n_clusters})")
        # gather 出的逐 group scale 应为正 (weight group 范数)
        gscales = clusters.gather(1, unpacked)
        assert bool((gscales > 0).all()), f"{prefix}: 非正 group scale"

        # ---- 稠密参考权重 ----
        dkey = f"{prefix}.weight"
        dfile = dense_files.setdefault(dense_idx[dkey],
                                       safe_open(f"{DENSE}/{dense_idx[dkey]}",
                                                 framework="pt", device="cpu"))
        dense_w = dfile.get_tensor(dkey).to(dev)

        # ---- 2/3. vLLM 两条路径 vs 稠密 BF16 ----
        for rows in (4, 512):
            x = torch.randn(rows, in_features, dtype=torch.bfloat16,
                            device=dev) / in_features**0.5
            y_ref = F.linear(x, dense_w)
            y_triton = triton_matmul(
                x, codes.to(dev), codebooks.to(dev), None, None,
                scales_clusters=clusters.to(dev),
                scales_indices=indices_packed.to(dev))
            y_generic = generic_dequantize_gemm(
                x, codes.to(dev), codebooks.to(dev), None,
                [out_features], None,
                scales_clusters=clusters.to(dev),
                scales_indices=indices_packed.to(dev))
            e_triton = rel_l2(y_triton, y_ref)
            e_generic = rel_l2(y_generic, y_ref)
            e_cross = rel_l2(y_triton, y_generic)
            status = "OK" if max(e_triton, e_generic) < 1e-2 else "FAIL"
            print(f"[{status}] L{layer_index} {name:24s} rows={rows:4d} "
                  f"triton={e_triton:.3e} generic={e_generic:.3e} "
                  f"cross={e_cross:.3e}", flush=True)
            assert status == "OK", f"{prefix} rows={rows} 误差超阈值"

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
