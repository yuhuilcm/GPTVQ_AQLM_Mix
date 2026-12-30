import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file, safe_open
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant.block_refine import refine_block, load_packed_for_layer, move_kwargs
from mix_quant.packed import PackedVQWeight
from scripts.run_full_quantization import get_text, save_atomic_bytes, packed_to_export, log_print
from scripts.run_paired_quant import move_kwargs as pk_move_kwargs


def parse_layers(spec, n_layers=64):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return sorted(set(i for i in out if 0 <= i < n_layers))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--base-shard-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--layers", default="0-63")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr-c", type=float, default=0.001)
    ap.add_argument("--lr-s", type=float, default=0.003)
    ap.add_argument("--micro-bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--max-log-s-delta", type=float, default=0.5)
    ap.add_argument("--input-mode", choices=["bf16", "sequential"], default="sequential")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-free-gib", type=float, default=6.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    shard_dir = work_dir / "v1_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "run.log"
    jsonl_path = work_dir / "blocks_log.jsonl"
    dev = torch.device(args.device)

    free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30
    if free_gib < args.min_free_gib:
        raise RuntimeError(f"free mem {free_gib:.2f} < {args.min_free_gib}")

    target_layers = parse_layers(args.layers)
    meta_pt = torch.load(Path(args.cache_dir) / "meta.pt", map_location="cpu", weights_only=False)
    layer_kwargs_cpu = meta_pt["layer_kwargs"]

    # Load hidden state propagation state for sequential mode
    seq_state_path = work_dir / "seq_inputs.pt"
    cur_X_tr = cur_X_va = None
    done_layers = set()
    if args.input_mode == "sequential" and args.resume and seq_state_path.exists():
        st = torch.load(seq_state_path, map_location="cpu", weights_only=True)
        cur_X_tr, cur_X_va = st["cur_X_tr"], st["cur_X_va"]
        done_layers = set(st["done_layers"])
        log_print(log_path, f"Resumed sequential input state: {len(done_layers)} layers done.")

    log_print(log_path, f"Loading BF16 model on CPU for decoder layers; layers={target_layers}, mode={args.input_mode}")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layers = text.layers
    del text.embed_tokens
    # Free norm/lm_head irrelevant to block-only forward? Keep norm tiny; layers list only used per target block.
    torch.cuda.empty_cache()

    # Copy non-target layers' baseline v1 shards directly into output so output shard_dir is complete
    import shutil
    base_shard_dir = Path(args.base_shard_dir)
    for li in range(64):
        dst_s = shard_dir / f"layers_{li:04d}.safetensors"
        dst_j = shard_dir / f"layers_{li:04d}.json"
        src_s = base_shard_dir / f"layers_{li:04d}.safetensors"
        src_j = base_shard_dir / f"layers_{li:04d}.json"
        if not dst_s.exists() and src_s.exists() and src_j.exists():
            shutil.copy2(src_s, dst_s)
            shutil.copy2(src_j, dst_j)

    for li in target_layers:
        if li in done_layers and (shard_dir / f"layers_{li:04d}.safetensors").exists():
            log_print(log_path, f"Skip layer {li} (already refined)")
            continue
        t0 = time.time()
        cache = load_file_tensors(Path(args.cache_dir) / f"layers_{li:04d}.safetensors")
        if args.input_mode == "sequential" and cur_X_tr is not None:
            X_tr, X_va = cur_X_tr, cur_X_va
        else:
            X_tr, X_va = cache["X_tr"], cache["X_val"]
        Y_tr, Y_va = cache["Y_tr"], cache["Y_val"]

        layer = layers[li].to(dev)
        packed_by_name = load_packed_for_layer(base_shard_dir if (li not in done_layers and args.input_mode == "bf16") else base_shard_dir, li)
        # Always refine on top of baseline shard for this layer (frozen baseline indices I)
        log_print(log_path, f"=== Refining block {li} (modules={len(packed_by_name)}, steps={args.steps}, input_mode={args.input_mode}) ===")

        refined_packed, info = refine_block(
            layer,
            packed_by_name,
            (X_tr, Y_tr),
            (X_va, Y_va),
            layer_kwargs_cpu,
            dev,
            steps=args.steps,
            lr_c=args.lr_c,
            lr_s=args.lr_s,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            eval_every=args.eval_every,
            max_log_s_delta=args.max_log_s_delta,
            cosine=True,
            seed=args.seed + li,
            log=lambda s: log_print(log_path, s),
        )

        export_tensors, export_metas = {}, {}
        for short, packed in refined_packed.items():
            key = f"model.language_model.layers.{li}.{short}"
            t, m, _ = packed_to_export(li, short, packed)
            export_tensors.update(t)
            export_metas[key] = m
        save_atomic_bytes(shard_dir / f"layers_{li:04d}.safetensors", lambda p: save_file(export_tensors, p, metadata={"format": "pt"}))
        save_atomic_bytes(shard_dir / f"layers_{li:04d}.json", lambda p: p.write_text(json.dumps(export_metas, indent=1)))

        if args.input_mode == "sequential":
            # Put refined weights into layer for next block's input propagation
            from modelutils import find_layers
            full = find_layers(layer)
            for short, packed in refined_packed.items():
                full[short].weight.data = packed.dequantize(device="cpu", dtype=torch.bfloat16)
            layer.to(dev)
            from mix_quant.layer_ops import forward_layer_batches
            lkw = move_kwargs(layer_kwargs_cpu, dev)
            cur_X_tr = forward_layer_batches(layer, X_tr, lkw, 2, dev, store_out=True)
            cur_X_va = forward_layer_batches(layer, X_va, lkw, 2, dev, store_out=True)
            layer.to("cpu")
            torch.cuda.empty_cache()
            done_layers.add(li)
            save_atomic_bytes(
                seq_state_path,
                lambda p: torch.save({"cur_X_tr": cur_X_tr, "cur_X_va": cur_X_va, "done_layers": sorted(done_layers)}, p),
            )

        info["layer_idx"] = li
        info["wall_seconds"] = time.time() - t0
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(info) + "\n")
        log_print(log_path, f"Block {li} exported and saved in {info['wall_seconds']:.1f}s; val NMSE change {info['val_rel_improve_pct']:+.2f}%")

    (work_dir / "BLOCK_REFINE_DONE.json").write_text(json.dumps({"layers": target_layers, "done": True}, indent=2))


def load_file_tensors(path):
    out = {}
    with safe_open(str(path), framework="pt") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


if __name__ == "__main__":
    main()
