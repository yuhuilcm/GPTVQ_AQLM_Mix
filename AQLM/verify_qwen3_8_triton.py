import argparse

import torch
from safetensors import safe_open
from vllm.model_executor.layers.quantization.aqlm import _aqlm_gemm_impl
from vllm.model_executor.layers.quantization.aqlm_dequant import generic_dequantize_gemm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument(
        "--prefix",
        default="model.language_model.layers.0.linear_attn.in_proj_qkv.",
    )
    parser.add_argument("--expected-codebooks", type=int, default=3)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--relative-l2-tolerance", type=float, default=0.001)
    args = parser.parse_args()
    input_dtype = getattr(torch, args.dtype)

    with safe_open(args.model_path, framework="pt", device="cpu") as handle:
        codes = handle.get_tensor(args.prefix + "codes").cuda()
        codebooks = handle.get_tensor(args.prefix + "codebooks").cuda()
        scales = handle.get_tensor(args.prefix + "scales").cuda()

    assert codes.shape[2] == args.expected_codebooks, codes.shape
    assert codebooks.shape[0] == args.expected_codebooks, codebooks.shape
    print("codes:", codes.shape, codes.dtype)
    print("codebooks:", codebooks.shape, codebooks.dtype)
    print("scales:", scales.shape, scales.dtype)

    for rows in (1, 4):
        torch.manual_seed(0)
        inputs = torch.randn(
            rows,
            codes.shape[1] * codebooks.shape[3],
            device="cuda",
            dtype=input_dtype,
        )
        expected = generic_dequantize_gemm(
            inputs, codes, codebooks, scales, [codes.shape[0]], None
        )
        actual = _aqlm_gemm_impl(
            inputs, codes, codebooks, scales, [codes.shape[0]], None
        )
        difference = (actual.float() - expected.float()).abs()
        relative_l2 = (
            difference.square().sum().sqrt() / expected.float().square().sum().sqrt()
        ).item()
        print(
            f"rows={rows}: max_abs={difference.max().item():.8f}, "
            f"mean_abs={difference.mean().item():.8f}, relative_l2={relative_l2:.8f}"
        )
        assert torch.isfinite(actual).all()
        assert actual.dtype == input_dtype
        assert relative_l2 < args.relative_l2_tolerance, relative_l2

    print(f"AQLM {args.expected_codebooks}x8 Triton numerical comparison passed")


if __name__ == "__main__":
    main()
