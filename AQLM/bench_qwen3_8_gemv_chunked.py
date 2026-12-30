"""分块累加 GEMV 微基准: 旧 kernel (BLOCK_G=0) vs 新 kernel (BLOCK_G=256)。

对照数值: scale4 稠密 BF16 参考 + 新旧 kernel 交叉误差;
性能: 单流 decode (rows=1) 与小 batch (rows=8) 的 do_bench 延迟。
"""
import sys

import torch
import triton
from safetensors import safe_open

sys.path.insert(
    0,
    "/data/miniforge3/envs/yuhui_aqlm/lib/python3.12/site-packages/vllm/"
    "model_executor/layers/quantization",
)
import aqlm_triton
from aqlm_triton import triton_matmul

PACKED = "/data/models/Qwen3.8-27B-Quant_AQLM-3bit-scale4-packed/model.safetensors"

MODULES = [
    (3, "mlp.down_proj"),       # G=2176 -> 原版 spill 最严重
    (3, "self_attn.q_proj"),    # G=640
    (0, "linear_attn.in_proj_qkv"),
]


def bench(fn):
    return triton.testing.do_bench(fn, warmup=10, rep=50)  # do_bench 返回 ms


def main():
    f = safe_open(PACKED, framework="pt", device="cpu")
    torch.manual_seed(0)
    for layer_index, name in MODULES:
        p = f"model.language_model.layers.{layer_index}.{name}."
        codes = f.get_tensor(p + "codes").cuda()
        codebooks = f.get_tensor(p + "codebooks").cuda()
        clusters = f.get_tensor(p + "scales_clusters").cuda()
        indices = f.get_tensor(p + "scales_indices").cuda()
        in_features = codes.shape[1] * 8
        for rows in (1, 8):
            x = torch.randn(rows, in_features, dtype=torch.bfloat16,
                            device="cuda") / in_features**0.5
            results = {}
            for block_g in (0, 256):
                aqlm_triton.GEMV_BLOCK_G = block_g
                y = triton_matmul(x, codes, codebooks, None, None,
                                  scales_clusters=clusters,
                                  scales_indices=indices)
                ms = bench(lambda: triton_matmul(
                    x, codes, codebooks, None, None,
                    scales_clusters=clusters, scales_indices=indices))
                results[block_g] = (y, ms)
            y_old, ms_old = results[0]
            y_new, ms_new = results[256]
            rel = ((y_new.float() - y_old.float()).norm()
                   / y_old.float().norm().clamp_min(1e-12)).item()
            print(f"L{layer_index} {name:22s} rows={rows} "
                  f"old={ms_old:8.3f}ms new={ms_new:8.3f}ms "
                  f"speedup={ms_old / ms_new:5.2f}x rel={rel:.2e}",
                  flush=True)


if __name__ == "__main__":
    main()
