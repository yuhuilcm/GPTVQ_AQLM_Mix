import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from mix_quant import ROOT
from mix_quant.calib import calibration_splits
from mix_quant.engine import Recipe, make_quantizer, run_gptq_object
from mix_quant.layer_ops import build_kwargs_by_type, forward_layer_batches, relative_l2_sq
from modelutils import find_layers
from gptq import GPTQ


def get_text(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def group_names_for_layer(layer, full):
    names = list(full.keys())
    if any(n.startswith("linear_attn.") for n in names):
        seq = [
            ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"],
            ["linear_attn.out_proj"],
            ["mlp.up_proj", "mlp.gate_proj"],
            ["mlp.down_proj"],
        ]
    else:
        seq = [
            ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
            ["self_attn.o_proj"],
            ["mlp.up_proj", "mlp.gate_proj"],
            ["mlp.down_proj"],
        ]
    return [[n for n in grp if n in full] for grp in seq if any(n in full for n in grp)]


def collect_h_no_out(layer, inps_cpu, layer_kwargs, batch_size, device, subset, g_dict):
    handles = []
    for name, g in g_dict.items():
        mod = subset[name]
        def mk(g=g):
            def fn(module, inp, out):
                g.add_batch(inp[0].data, out.data)
            return fn
        handles.append(mod.register_forward_hook(mk()))
    try:
        with torch.no_grad():
            n = inps_cpu.shape[0]
            assert n % batch_size == 0
            for b0 in range(0, n, batch_size):
                xb = inps_cpu[b0:b0 + batch_size].to(device)
                _ = layer(xb, **layer_kwargs)
    finally:
        for h in handles:
            h.remove()


def save_torch_atomic(obj, path):
    import os
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs-json", required=True, help="JSON list of {tag, calib, recipe dict}")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "layer_blocks"))
    ap.add_argument("--only-tags", default="")
    ap.add_argument("--min-free-gib", type=float, default=8.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = torch.device(args.device)
    free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30
    print(f"Starting on {args.device}, free GPU memory {free_gib:.2f} GiB", flush=True)
    if free_gib < args.min_free_gib:
        raise RuntimeError(f"Need >= {args.min_free_gib} GiB free GPU memory, got {free_gib:.2f}")

    jobs = json.loads(Path(args.jobs_json).read_text())
    if args.only_tags:
        want = set(args.only_tags.split(","))
        jobs = [j for j in jobs if j["tag"] in want]

    out_root = Path(args.out_root) / f"layers{args.start_layer}_{args.start_layer+args.num_layers-1}"
    out_root.mkdir(parents=True, exist_ok=True)

    build_cal, report, _, _ = calibration_splits(n_train=args.n_train)
    sel_ids = report["sel_ids"]
    rep_w_ids = report["report_wiki_ids"]
    rep_a_ids = report["report_agent_ids"]

    print("Loading model on CPU ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layers = text.layers
    layer_indices = list(range(args.start_layer, args.start_layer + args.num_layers))

    # kwargs_map maps layer_type -> kwargs dict (batch shape fixed).
    kwargs_map = build_kwargs_by_type(text, args.batch_size, 2048, dev)

    # Snapshot original Linear weights on CPU for target layers.
    orig_lw_path = out_root / "orig_linear_weights.pt"
    if orig_lw_path.exists():
        orig_lw = torch.load(orig_lw_path, weights_only=True)
    else:
        orig_lw = {}
        for li in layer_indices:
            full = find_layers(layers[li])
            orig_lw[li] = {n: m.weight.data.detach().cpu().clone() for n, m in full.items()}
        save_torch_atomic(orig_lw, orig_lw_path)

    # Compute original BF16 layer inputs at start_layer and teacher outputs after each target layer.
    teacher_cache_path = out_root / f"teacher_ref_bs{args.batch_size}.pt"
    if teacher_cache_path.exists():
        teacher_ref = torch.load(teacher_cache_path, weights_only=True)
    else:
        teacher_ref = {"start_inputs": {}, "after_layer": {}}
        for label, ids_cpu in [("wiki", rep_w_ids), ("agent", rep_a_ids)]:
            x_cpu = text.embed_tokens(ids_cpu)
            # Stream original prefix layers 0..start_layer-1 to get exact layer-start input.
            for li in range(0, args.start_layer):
                layer = layers[li].to(dev)
                lt = text.config.layer_types[li]
                x_cpu = forward_layer_batches(layer, x_cpu, kwargs_map[lt], args.batch_size, dev)
                layer.to("cpu")
                torch.cuda.empty_cache()
            teacher_ref["start_inputs"][label] = x_cpu
            for li in layer_indices:
                layer = layers[li].to(dev)
                x_cpu = forward_layer_batches(layer, x_cpu, kwargs_map[text.config.layer_types[li]], args.batch_size, dev)
                layer.to("cpu")
                torch.cuda.empty_cache()
                teacher_ref["after_layer"][(label, li)] = x_cpu
        save_torch_atomic(teacher_ref, teacher_cache_path)

    # Precompute candidate start inputs for train and sel (exact prefix only when start_layer==0; else BF16 prefix).
    train_ids_by_cal = {cal: build_cal(cal) for cal in set(j["calib"] for j in jobs)}
    prefix_start_inputs = {}
    for label, ids_cpu in [("sel", sel_ids)] + [(f"train_{cal}", t) for cal, t in train_ids_by_cal.items()]:
        x_cpu = text.embed_tokens(ids_cpu)
        for li in range(0, args.start_layer):
            layer = layers[li].to(dev)
            x_cpu = forward_layer_batches(layer, x_cpu, kwargs_map[text.config.layer_types[li]], args.batch_size, dev)
            layer.to("cpu")
            torch.cuda.empty_cache()
        prefix_start_inputs[label] = x_cpu

    for job in jobs:
        tag = job["tag"]
        cal = job["calib"]
        recipe = Recipe(**job["recipe"])
        job_dir = out_root / tag
        job_dir.mkdir(parents=True, exist_ok=True)
        summary_path = job_dir / "summary.json"
        if summary_path.exists() and not args.force:
            print(f"Skipping completed job {tag}", flush=True)
            continue

        print(f"=== JOB {tag} calib={cal} recipe={recipe.name} ===", flush=True)
        job_t0 = time.time()
        # Restore original weights on CPU before job.
        for li in layer_indices:
            full = find_layers(layers[li])
            for n, m in full.items():
                m.weight.data.copy_(orig_lw[li][n])

        train_in = prefix_start_inputs[f"train_{cal}"].clone()
        sel_in = prefix_start_inputs["sel"].clone()
        rep_in = {label: teacher_ref["start_inputs"][label].clone() for label in ("wiki", "agent")}
        quant_lw = {}
        layer_metrics = []
        if (job_dir / "layer_metrics.json").exists() and (job_dir / "quant_weights.pt").exists() and not args.force:
            layer_metrics = json.loads((job_dir / "layer_metrics.json").read_text())["layers"]
            quant_lw = torch.load(job_dir / "quant_weights.pt", weights_only=True)
            # Note: resume only supports completed prefix layers consistently tracked below.

        start_done = len(layer_metrics)
        # For simplicity recompute candidate propagation through already-done layers from saved weights if resuming.
        if start_done > 0:
            for li_done in layer_indices[:start_done]:
                layer = layers[li_done].to(dev)
                for n, m in find_layers(layer).items():
                    m.weight.data.copy_(quant_lw[li_done][n].to(dev))
                train_in = forward_layer_batches(layer, train_in, kwargs_map[text.config.layer_types[li_done]], args.batch_size, dev)
                sel_in = forward_layer_batches(layer, sel_in, kwargs_map[text.config.layer_types[li_done]], args.batch_size, dev)
                for label in ("wiki", "agent"):
                    rep_in[label] = forward_layer_batches(layer, rep_in[label], kwargs_map[text.config.layer_types[li_done]], args.batch_size, dev)
                layer.to("cpu")

        for li in layer_indices[start_done:]:
            lt = text.config.layer_types[li]
            lkw = kwargs_map[lt]
            t_layer0 = time.time()
            layer = layers[li].to(dev)
            full = find_layers(layer)

            # Local teacher reference on current candidate inputs before quantizing this layer.
            ref_local = {}
            for label in ("wiki", "agent"):
                ref_local[label] = forward_layer_batches(layer, rep_in[label], lkw, args.batch_size, dev, store_out=True)

            groups = group_names_for_layer(layer, full)
            for g_idx, names in enumerate(groups):
                subset = {n: full[n] for n in names}

                # H_train on candidate train inputs
                g_train = {}
                for n in names:
                    g = GPTQ(subset[n])
                    g.H = g.H.to(dev)
                    g.dev = dev
                    g.quantizer = make_quantizer(recipe)
                    g.quantizer.configure(recipe.wbits, perchannel=True, sym=False, mse=False)
                    g_train[n] = g
                collect_h_no_out(layer, train_in, lkw, args.batch_size, dev, subset, g_train)

                # H_sel on fixed sel inputs propagated through previous layers of candidate
                g_sel = {}
                for n in names:
                    gs = GPTQ(subset[n])
                    gs.H = gs.H.to(dev)
                    gs.dev = dev
                    g_sel[n] = gs
                # Temporarily collect sel H by swapping hook mapping
                handles = []
                for n in names:
                    gs = g_sel[n]
                    def mk_sel(gs=gs):
                        def fn(mod, inp, out):
                            gs.add_batch(inp[0].data, out.data)
                        return fn
                    handles.append(subset[n].register_forward_hook(mk_sel()))
                try:
                    with torch.no_grad():
                        for b0 in range(0, sel_in.shape[0], args.batch_size):
                            _ = layer(sel_in[b0:b0 + args.batch_size].to(dev), **lkw)
                finally:
                    for h in handles:
                        h.remove()

                # Quantize each module in group
                for n in names:
                    print(f"  L{li} group{g_idx} {n} quant ...", flush=True)
                    H_sel_cpu = g_sel[n].H.detach().cpu()
                    g_sel[n].H = None
                    run_gptq_object(g_train[n], H_sel_cpu, recipe, dev, log=lambda s: print(s, flush=True))
                    g_train[n].H = None
                del g_train, g_sel
                torch.cuda.empty_cache()

            # Compute propagated outputs with fully quantized layer.
            new_train = forward_layer_batches(layer, train_in, lkw, args.batch_size, dev, store_out=True)
            new_sel = forward_layer_batches(layer, sel_in, lkw, args.batch_size, dev, store_out=True)
            new_rep = {}
            lm_rec = {"layer_idx": li, "layer_type": lt, "quant_seconds": time.time() - t_layer0}
            for label in ("wiki", "agent"):
                q_out = forward_layer_batches(layer, rep_in[label], lkw, args.batch_size, dev, store_out=True)
                local_nmse = relative_l2_sq(q_out - ref_local[label], ref_local[label])
                prop_nmse = relative_l2_sq(q_out - teacher_ref["after_layer"][(label, li)], teacher_ref["after_layer"][(label, li)])
                lm_rec[f"local_rel_mse_{label}"] = local_nmse
                lm_rec[f"prop_rel_mse_{label}"] = prop_nmse
                new_rep[label] = q_out
            print(f"  L{li} local wiki/agent={lm_rec['local_rel_mse_wiki']:.5e}/{lm_rec['local_rel_mse_agent']:.5e} "
                  f"prop wiki/agent={lm_rec['prop_rel_mse_wiki']:.5e}/{lm_rec['prop_rel_mse_agent']:.5e} "
                  f"layer_t={time.time()-t_layer0:.1f}s", flush=True)

            train_in, sel_in, rep_in = new_train, new_sel, new_rep
            quant_lw[li] = {n: m.weight.data.detach().cpu().clone() for n, m in full.items()}
            layer_metrics.append(lm_rec)
            save_torch_atomic(quant_lw, job_dir / "quant_weights.pt")
            (job_dir / "layer_metrics.json").write_text(json.dumps({"layers": layer_metrics}, indent=2))

            layer.to("cpu")
            torch.cuda.empty_cache()

        summary = {
            "tag": tag,
            "calibration": cal,
            "recipe": recipe.to_dict(),
            "layers": layer_metrics,
            "final_block_rel_mse_wiki": layer_metrics[-1]["prop_rel_mse_wiki"],
            "final_block_rel_mse_agent": layer_metrics[-1]["prop_rel_mse_agent"],
            "wall_seconds": time.time() - job_t0,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"JOB DONE {tag} in {summary['wall_seconds']:.1f}s: final wiki/agent rel={summary['final_block_rel_mse_wiki']:.5e}/{summary['final_block_rel_mse_agent']:.5e}", flush=True)


if __name__ == "__main__":
    main()
