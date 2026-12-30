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

import mix_quant
from mix_quant.engine import Recipe, run_gptq_object
from mix_quant.layer_ops import forward_layer_batches
from scripts.run_full_quantization import (
    get_text,
    group_names_for_layer,
    save_atomic_bytes,
    packed_to_export,
    log_print,
)
from modelutils import find_layers
from gptq import GPTQ


def move_kwargs(kwargs, dev):
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(dev)
        elif isinstance(v, tuple) and v and all(isinstance(t, torch.Tensor) for t in v):
            out[k] = tuple(t.to(dev) for t in v)
        elif isinstance(v, list) and v and all(isinstance(t, torch.Tensor) for t in v):
            out[k] = [t.to(dev) for t in v]
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fwd-batch-size", type=int, default=2)
    ap.add_argument("--h-batch-size", type=int, default=1)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--n-sel", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale-n-bits", type=int, default=4)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--blocksize", type=int, default=128)
    ap.add_argument("--kmeans-iters", type=int, default=100)
    ap.add_argument("--true-sequential", action="store_true")
    ap.add_argument("--refine-steps", type=int, default=0)
    ap.add_argument("--index-opt-sweeps", type=int, default=0)
    ap.add_argument("--index-opt-damp", type=float, default=0.2)
    ap.add_argument("--index-opt-method", default="jacobi", choices=["jacobi", "gs"])
    ap.add_argument("--gptq-comp-lookup", action="store_true")
    ap.add_argument("--gptq-lookup-metric", default="orig", choices=["orig", "inv_d2", "inv_d", "none"])
    ap.add_argument("--idx-agent-ratio", type=float, default=0.0)
    ap.add_argument("--n-agent-cal", type=int, default=64)
    ap.add_argument("--refine-lr-c", type=float, default=0.004)
    ap.add_argument("--refine-lr-s", type=float, default=0.02)
    ap.add_argument("--refine-cosine", action="store_true")
    ap.add_argument("--refine-eval-every", type=int, default=8)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=4)
    ap.add_argument("--min-free-gib", type=float, default=7.0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    shard_dir = work_dir / "v1_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "run.log"
    jsonl_path = work_dir / "layers_log.jsonl"

    dev = torch.device(args.device)
    free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30
    if free_gib < args.min_free_gib:
        raise RuntimeError(f"Free GPU memory {free_gib:.2f} GiB < {args.min_free_gib} GiB on {dev}")

    recipe = Recipe(
        name=f"w3_s{args.scale_n_bits}_{args.index_opt_method}{args.index_opt_sweeps}d{args.index_opt_damp}_lk{args.gptq_lookup_metric}{int(args.gptq_comp_lookup)}",
        wbits=3.0,
        vq_dim=2,
        groupsize=4096,
        columns_per_group=256,
        scale_blocksize=64,
        scale_n_bits=args.scale_n_bits,
        scale_norm="max",
        scale_domain="log",
        codebook_bitwidth=8,
        kmeans_iters=args.kmeans_iters,
        assignment_chunk_size=8192,
        kmeans_init_method="mahalanobis",
        include_m_step=True,
        percdamp=args.percdamp,
        blocksize=args.blocksize,
        hessian_weighted_lookups=True,
        refine_steps=args.refine_steps,
        refine_lr_c=args.refine_lr_c,
        refine_lr_s=args.refine_lr_s,
        refine_cosine=args.refine_cosine,
        refine_eval_every=args.refine_eval_every,
        reassign_rounds=0,
        index_opt_sweeps=args.index_opt_sweeps,
        index_opt_damp=args.index_opt_damp,
        index_opt_agent_ratio=args.idx_agent_ratio,
        index_opt_method=args.index_opt_method,
        gptq_comp_lookup=args.gptq_comp_lookup,
        gptq_lookup_metric=args.gptq_lookup_metric,
    )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datautils import get_loaders

    trainloader, _ = get_loaders(
        "wikitext2", nsamples=args.nsamples, seed=args.seed, model=args.model_path, seqlen=2048
    )
    sel_loader_all, _ = get_loaders(
        "wikitext2", nsamples=args.nsamples + args.n_sel, seed=args.seed + 1000,
        model=args.model_path, seqlen=2048,
    )
    train_ids = torch.cat([b[0] for b in trainloader], dim=0).contiguous()
    train_set = {t.numpy().tobytes() for t in train_ids}
    sel_list = []
    for b in sel_loader_all:
        t = b[0]
        if t.numpy().tobytes() not in train_set:
            sel_list.append(t)
        if len(sel_list) == args.n_sel:
            break
    assert len(sel_list) == args.n_sel, "not enough disjoint sel sequences"
    sel_ids = torch.cat(sel_list, dim=0).contiguous()
    agent_ids = torch.load(Path(__file__).resolve().parents[1] / "gptvq_quant/agent_cal/cal_segments.pt", weights_only=True)[: args.n_agent_cal].contiguous() if args.idx_agent_ratio > 0 else None

    run_cfg = {
        "args": vars(args),
        "recipe": recipe.to_dict(),
        "train_ids_sha": __import__("hashlib").sha256(train_ids.numpy().tobytes()).hexdigest()[:16],
        "sel_ids_sha": __import__("hashlib").sha256(sel_ids.numpy().tobytes()).hexdigest()[:16],
    }
    cfg_path = work_dir / "run_config.json"
    if cfg_path.exists() and args.resume:
        old_cfg = json.loads(cfg_path.read_text())
        assert old_cfg == run_cfg, "Resume run_config mismatch!"
    else:
        cfg_path.write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False))

    state_path = work_dir / "state_hidden.pt"
    start_li = args.start_layer
    train_in = sel_in = agent_in = None
    layer_kwargs_cpu = None
    total_start = time.time()
    elapsed_prior = 0.0

    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        start_li = st["next_layer"]
        train_in, sel_in = st["train_in"], st["sel_in"]
        agent_in = st.get("agent_in")
        layer_kwargs_cpu = st["layer_kwargs"]
        elapsed_prior = float(st.get("elapsed_seconds", 0.0))
        log_print(log_path, f"Resuming from layer {start_li} (elapsed prior {elapsed_prior/3600:.2f}h)")

    log_print(log_path, f"Free mem {free_gib:.2f} GiB. Loading model BF16 on CPU ...")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layers = text.layers
    ltypes = list(text.config.layer_types)
    log_print(log_path, f"Loaded model. train={train_ids.shape[0]} sel={sel_ids.shape[0]} fwd_bs={args.fwd_batch_size}")

    if train_in is None or layer_kwargs_cpu is None:
        n_tr, n_sel = train_ids.shape[0], sel_ids.shape[0]
        inps_gpu = torch.zeros((n_tr, 2048, model.config.hidden_size), dtype=torch.bfloat16, device=dev)
        sel_in_gpu = torch.zeros((n_sel, 2048, model.config.hidden_size), dtype=torch.bfloat16, device=dev)
        cache = {"i": 0, "kwargs": None}

        class Catcher(torch.nn.Module):
            def __init__(self, module, store):
                super().__init__()
                self.module = module
                self.store = store
                self.idx = 0

            def forward(self, inp, **kwargs):
                self.store[self.idx] = inp.reshape(inp.shape[-2], inp.shape[-1])
                self.idx += 1
                if cache["kwargs"] is None:
                    cache["kwargs"] = kwargs
                raise ValueError

        orig0 = layers[0]
        layers[0] = Catcher(orig0, inps_gpu)
        text.embed_tokens.to(dev)
        for j in range(n_tr):
            try:
                model(train_ids[j].unsqueeze(0).to(dev))
            except ValueError:
                pass

        sc = Catcher(orig0, sel_in_gpu)
        layers[0] = sc
        for j in range(n_sel):
            try:
                model(sel_ids[j].unsqueeze(0).to(dev))
            except ValueError:
                pass
        agent_in = None
        if agent_ids is not None:
            ag_in_gpu = torch.zeros((agent_ids.shape[0], 2048, model.config.hidden_size), dtype=torch.bfloat16, device=dev)
            layers[0] = Catcher(orig0, ag_in_gpu)
            for j in range(agent_ids.shape[0]):
                try:
                    model(agent_ids[j].unsqueeze(0).to(dev))
                except ValueError:
                    pass
            agent_in = ag_in_gpu.cpu()
            del ag_in_gpu
        layers[0] = orig0.cpu()
        text.embed_tokens = text.embed_tokens.cpu()
        text.norm = text.norm.cpu()
        torch.cuda.empty_cache()
        train_in = inps_gpu.cpu()
        sel_in = sel_in_gpu.cpu()
        del inps_gpu, sel_in_gpu, sc
        torch.cuda.empty_cache()
        layer_kwargs_cpu = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in cache["kwargs"].items()}
        log_print(log_path, "Captured layer-0 inputs and official layer_kwargs via Catcher.")

    end_layer = min(len(layers), args.start_layer + args.num_layers)
    n_tr, n_sel = train_in.shape[0], sel_in.shape[0]

    for li in range(start_li, end_layer):
        lt = ltypes[li]
        t_layer = time.time()
        layer = layers[li].to(dev)
        layer.eval()
        lkw = move_kwargs(layer_kwargs_cpu, dev)
        full = find_layers(layer)
        groups = group_names_for_layer(layer, full) if args.true_sequential else [list(full.keys())]
        export_tensors, export_metas, module_records = {}, {}, []
        torch.cuda.reset_peak_memory_stats(dev)
        log_print(log_path, f"=== Layer {li} ({lt}), true_seq={args.true_sequential}, groups={len(groups)} ===")

        for gi, names in enumerate(groups):
            subset = {n: full[n] for n in names}
            g_tr, g_sel = {}, {}
            for n in names:
                for dct in ((g_tr, g_sel) if args.refine_steps > 0 else (g_tr,)):
                    from mix_quant.engine import make_quantizer
                    g = GPTQ(subset[n])
                    g.quantizer = make_quantizer(recipe)
                    g.quantizer.configure(recipe.wbits, perchannel=True, sym=False, mse=False)
                    dct[n] = g

            active = {"d": g_tr}
            handles = []

            def mk(n=n):
                def fn(module, inp, out):
                    cur = active["d"][n]
                    cur.add_batch(inp[0].data, out.data)
                return fn

            for n in names:
                handles.append(subset[n].register_forward_hook(mk(n)))

            t_h = time.time()
            h_ag_cpu = {}
            if agent_in is not None:
                g_ag = {n: GPTQ(subset[n]) for n in names}
                active["d"] = g_ag
                with torch.no_grad():
                    hbs = args.h_batch_size
                    for b0 in range(0, agent_in.shape[0], hbs):
                        xb = agent_in[b0:b0 + hbs].to(dev)
                        out = layer(xb, **lkw)
                for n in names:
                    h_ag_cpu[n] = g_ag[n].H.detach().cpu().clone()
                    g_ag[n].H = None
                del g_ag
                active["d"] = g_tr
            with torch.no_grad():
                hbs = args.h_batch_size
                assert n_tr % hbs == 0
                for b0 in range(0, n_tr, hbs):
                    xb = train_in[b0:b0 + hbs].to(dev)
                    out = layer(xb, **lkw)
                if args.refine_steps > 0:
                    active["d"] = g_sel
                if args.n_sel > 0 and args.refine_steps > 0:
                    assert n_sel % hbs == 0
                    for b0 in range(0, n_sel, hbs):
                        xb = sel_in[b0:b0 + hbs].to(dev)
                        out = layer(xb, **lkw)
            for h in handles:
                h.remove()
            torch.cuda.empty_cache()

            h_sel_cpu = {n: (g_sel[n].H.detach().cpu().clone() if args.refine_steps > 0 else torch.eye(1)) for n in names}
            for g in g_tr.values():
                g.H = g.H.cpu()
            if args.refine_steps > 0:
                for gs in g_sel.values():
                    gs.H = None
            del g_sel
            log_print(log_path, f"  group {gi} H collected in {time.time()-t_h:.1f}s (peak {torch.cuda.max_memory_allocated(dev)/2**30:.2f} GiB)")

            for n in names:
                packed, _orig_w, info = run_gptq_object(
                    g_tr[n], h_sel_cpu[n], recipe, dev,
                    log=lambda s, lp=log_path: log_print(lp, "    " + s),
                    H_agent_cpu=h_ag_cpu.get(n),
                )
                _orig_w = None
                tensors, meta, key = packed_to_export(li, n, packed)
                export_tensors.update(tensors)
                export_metas[key] = meta
                rec = {
                    "module": n,
                    "gptq_seconds": info.get("gptq_seconds"),
                    "best_step": info.get("best_step"),
                    "best_train_rel_mse": info.get("best_train_rel_mse"),
                    "best_sel_rel_mse": info.get("best_sel_rel_mse"),
                }
                module_records.append(rec)
                log_print(
                    log_path,
                    f"  L{li} {n} done (gptq {info.get('gptq_seconds'):.1f}s, iopt {info.get('index_opt_seconds', 0):.1f}s, "
                    f"best_step={info.get('best_step')}, sel_rel={info.get('best_sel_rel_mse')})",
                )
                g_tr[n].assignments = None
                g_tr[n].quantizer.all_centroids = []
                g_tr[n].quantizer = None
                g_tr.pop(n, None)
                del packed, tensors
                torch.cuda.empty_cache()

            del g_tr, h_sel_cpu, h_ag_cpu
            torch.cuda.empty_cache()

        train_in = forward_layer_batches(layer, train_in, lkw, args.fwd_batch_size, dev, store_out=True)
        if n_sel > 0:
            sel_in = forward_layer_batches(layer, sel_in, lkw, args.fwd_batch_size, dev, store_out=True)
        if agent_in is not None:
            agent_in = forward_layer_batches(layer, agent_in, lkw, args.fwd_batch_size, dev, store_out=True)
        layer.to("cpu")
        del full
        torch.cuda.empty_cache()

        shard_path = shard_dir / f"layers_{li:04d}.safetensors"
        meta_path = shard_dir / f"layers_{li:04d}.json"
        save_atomic_bytes(shard_path, lambda p: save_file(export_tensors, p, metadata={"format": "pt"}))
        save_atomic_bytes(meta_path, lambda p: p.write_text(json.dumps(export_metas, indent=1)))

        layer_sec = time.time() - t_layer
        layer_rec = {
            "layer_idx": li,
            "layer_type": lt,
            "layer_seconds": layer_sec,
            "elapsed_total_seconds": elapsed_prior + (time.time() - total_start),
            "modules": module_records,
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(layer_rec) + "\n")
        log_print(log_path, f"Layer {li} complete in {layer_sec:.1f}s, total {(elapsed_prior + time.time() - total_start)/3600:.3f} h")

        next_li = li + 1
        if next_li % args.ckpt_every == 0 or next_li == end_layer:
            st_obj = {
                "next_layer": next_li,
                "train_in": train_in,
                "sel_in": sel_in,
                "agent_in": agent_in,
                "layer_kwargs": layer_kwargs_cpu,
                "elapsed_seconds": elapsed_prior + (time.time() - total_start),
            }
            save_atomic_bytes(state_path, lambda p: torch.save(st_obj, p))

    total_sec = elapsed_prior + (time.time() - total_start)
    log_print(log_path, f"All target layers [{start_li}, {end_layer}) done in {total_sec:.1f}s ({total_sec/3600:.3f} h).")
    (work_dir / "QUANT_DONE.json").write_text(json.dumps({"quant_seconds": total_sec, "layers": [start_li, end_layer]}, indent=2))


if __name__ == "__main__":
    main()
