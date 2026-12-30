"""Compare a saved GPTVQ lookup artifact with its dense HF checkpoint."""

import argparse

import torch
from transformers import AutoModelForCausalLM

from vq_export import reconstruct_layer_weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", help="Directory containing model weights and vq_model.pt")
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir, torch_dtype="auto"
    )
    modules = dict(model.named_modules())
    artifact = torch.load(
        f"{args.checkpoint_dir}/vq_model.pt", map_location="cpu", weights_only=False
    )

    worst_error = 0.0
    failed = []
    for name, state in artifact["layers"].items():
        if name not in modules:
            failed.append((name, "module missing from HF model"))
            continue
        expected = modules[name].weight.detach().cpu()
        rebuilt = reconstruct_layer_weight(state).to(dtype=expected.dtype)
        error = (expected.float() - rebuilt.float()).abs().max().item()
        worst_error = max(worst_error, error)
        if error > args.atol:
            failed.append((name, f"max_abs_error={error:.6g}"))

    print(f"checked_layers={len(artifact['layers'])}")
    print(f"worst_max_abs_error={worst_error:.6g}")
    if failed:
        for name, reason in failed:
            print(f"FAIL {name}: {reason}")
        raise SystemExit(1)
    print("PASS: VQ lookup reconstruction matches the dense checkpoint within tolerance")


if __name__ == "__main__":
    main()
