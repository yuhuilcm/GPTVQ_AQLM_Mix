import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gptvq_quant/gptvq"))

from mix_quant.e2e_refine import (
    E2EVQLinear,
    attach_e2e_to_model,
    enable_layer_checkpointing,
    lm_head_ce_loss,
    WarmupCosineLR,
)
from mix_quant.block_refine import load_packed_for_layer
from scripts.run_full_quantization import get_text, packed_to_export, save_atomic_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--out-shard-dir", required=True)
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr-c", type=float, default=2e-4)
    ap.add_argument("--lr-s", type=float, default=5e-4)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--max-log-s-delta", type=float, default=0.5)
    ap.add_argument("--ste-c", action="store_true", help="Keep C as FP32 master and apply STE INT8 quantization in forward only")
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--n-train", type=int, default=320)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--resume-from-cs", default=None, help="Optional .pt with state_dict of (C_param, log_s) per key 'li:short'")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device(args.device)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    out_dir = Path(args.out_shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if getattr(model.config, "hidden_size", None) is None:
        model.config.hidden_size = model.config.text_config.hidden_size
    text = get_text(model)
    text.config.use_cache = False

    packed_all = {li: load_packed_for_layer(args.shard_dir, li) for li in range(len(text.layers))}
    _, e2e_map, _ = attach_e2e_to_model(model, packed_all, dev, max_log_s_delta=args.max_log_s_delta, ste_c=args.ste_c)
    del packed_all
    text.embed_tokens.to(dev)
    text.rotary_emb.to(dev)
    for n, mod in model.named_modules():
        if "norm" in n and not any(isinstance(m, torch.nn.Linear) for m in mod.modules()):
            mod.to(dev)
    lm_head = model.get_output_embeddings()
    lm_head.to(dev)
    lm_head.weight.requires_grad_(False)
    for p in model.parameters():
        p.requires_grad_(False)
    for e in e2e_map.values():
        e.C_param.requires_grad_(True)
        e.log_s.requires_grad_(True)

    if args.resume_from_cs:
        cs = torch.load(args.resume_from_cs, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for key, (c_val, ls_val) in cs.items():
                li, short = key.split("|", 1)
                e = e2e_map[(int(li), short)]
                e.C_param.copy_(c_val.to(dev))
                e.log_s.copy_(ls_val.to(dev))

    enable_layer_checkpointing(text)
    torch.cuda.empty_cache()
    log(f"Attached {len(e2e_map)} E2E linears. GPU mem {torch.cuda.memory_allocated()/2**30:.2f} GiB")

    from datautils import get_loaders
    n_pool = args.n_train + args.n_val + 32
    trainloader, _ = get_loaders("wikitext2", nsamples=n_pool, seed=args.data_seed, model=args.model_path, seqlen=args.seq_len)
    pool = torch.cat([b[0] for b in trainloader], dim=0)
    seen = set()
    uniq = []
    for t in pool:
        b = t.numpy().tobytes()
        if b not in seen:
            seen.add(b)
            uniq.append(t)
    assert len(uniq) >= args.n_train + args.n_val
    train_ids = torch.stack(uniq[: args.n_train], dim=0).contiguous()
    val_ids = torch.stack(uniq[args.n_train : args.n_train + args.n_val], dim=0).contiguous()
    del pool, uniq

    @torch.no_grad()
    def val_nll():
        nlls = []
        for i in range(val_ids.shape[0]):
            ids = val_ids[i][None, :].to(dev)
            hidden = text(input_ids=ids, use_cache=False).last_hidden_state
            loss = lm_head_ce_loss(hidden, lm_head, ids)
            nlls.append(loss.float().item())
        return sum(nlls) / len(nlls)

    best_vn = val_nll()
    log(f"Step 0 val NLL={best_vn:.6f} (val PPL={math.exp(best_vn):.4f}) on {args.n_val} held-out wiki train seqs")
    best_state = {
        f"{li}|{short}": (e.C_param.detach().cpu().clone(), e.log_s.detach().cpu().clone())
        for (li, short), e in e2e_map.items()
    }
    best_step = 0
    history = [{"step": 0, "val_nll": best_vn}]

    params = [
        {"params": [e.C_param for e in e2e_map.values()], "lr": args.lr_c},
        {"params": [e.log_s for e in e2e_map.values()], "lr": args.lr_s},
    ]
    opt = torch.optim.AdamW(params, betas=(0.9, args.beta2), eps=1e-8, weight_decay=0.0, fused=True)
    sched = WarmupCosineLR(params, args.steps, warmup_steps=args.warmup_steps, min_ratio=args.min_lr_ratio)
    gen = torch.Generator().manual_seed(args.data_seed + 999)
    order = torch.randperm(train_ids.shape[0], generator=gen).tolist()
    cursor = [0]

    def next_one():
        if cursor[0] >= len(order):
            order[:] = torch.randperm(train_ids.shape[0], generator=gen).tolist()
            cursor[0] = 0
        t = train_ids[order[cursor[0]]][None, :].to(dev)
        cursor[0] += 1
        return t

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        sched.step(step)
        ts = time.time()
        losses = []
        for micro in range(args.grad_accum):
            ids1 = next_one()
            hidden = text(input_ids=ids1, use_cache=False).last_hidden_state
            loss = lm_head_ce_loss(hidden, lm_head, ids1) / args.grad_accum
            loss.backward()
            losses.append(loss.item() * args.grad_accum)
            del hidden, loss, ids1
        gn = torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], args.clip_grad)
        opt.step()
        with torch.no_grad():
            for e in e2e_map.values():
                e.post_step_project()
        opt.zero_grad(set_to_none=True)
        step_dt = time.time() - ts

        rec = {"step": step, "train_loss": sum(losses) / len(losses), "gnorm": float(gn), "step_sec": round(step_dt, 2)}
        if step % args.eval_every == 0 or step == args.steps:
            vn = val_nll()
            rec["val_nll"] = vn
            marker = ""
            if vn < best_vn:
                best_vn = vn
                best_step = step
                best_state = {
                    f"{li}|{short}": (e.C_param.detach().cpu().clone(), e.log_s.detach().cpu().clone())
                    for (li, short), e in e2e_map.items()
                }
                marker = " *BEST*"
            log(f"step {step}/{args.steps}: train_loss={rec['train_loss']:.4f} val_nll={vn:.6f} (val_ppl={math.exp(vn):.4f}, best={best_vn:.6f}@{best_step}) gnorm={float(gn):.3f} {step_dt:.1f}s{marker}")
            torch.save(best_state, out_dir / "best_cs.pt")
        else:
            log(f"step {step}/{args.steps}: train_loss={rec['train_loss']:.4f} gnorm={float(gn):.3f} {step_dt:.1f}s")
        history.append(rec)

    log(f"Training done in {(time.time()-t_start)/60:.1f} min. Best step {best_step}, best val_nll {best_vn:.6f}. Exporting v1_shards ...")
    from mix_quant.packed import PackedVQWeight
    for li in range(len(text.layers)):
        layer_e = {short: e for (l2, short), e in e2e_map.items() if l2 == li}
        export_tensors, export_metas = {}, {}
        for short, e in layer_e.items():
            c_b, ls_b = best_state[f"{li}|{short}"]
            from mix_quant.e2e_refine import quantize_cb_int8_tensor
            packed = PackedVQWeight(
                quantize_cb_int8_tensor(c_b.float().cpu()), e.indices_u8_cpu.cpu().clone(),
                ls_b.float().exp().half().float().cpu(),
                e.rpg, e.cpg, e.bs, e.D,
            )
            tensors, meta, key = packed_to_export(li, short, packed)
            export_tensors.update(tensors)
            export_metas[key] = meta
        shard_path = out_dir / f"layers_{li:04d}.safetensors"
        meta_path = out_dir / f"layers_{li:04d}.json"
        save_atomic_bytes(shard_path, lambda p, d=export_tensors: save_file(d, str(p), metadata={"format": "pt"}))
        save_atomic_bytes(meta_path, lambda p, m=export_metas: Path(p).write_text(json.dumps(m, indent=1)))

    summary = {
        "args": vars(args),
        "best_step": best_step,
        "init_val_nll": history[0]["val_nll"],
        "best_val_nll": best_vn,
        "total_wall_minutes": (time.time() - t_start) / 60.0,
        "history": history,
    }
    (out_dir / "e2e_train_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Exported shards to {out_dir}")


if __name__ == "__main__":
    main()
