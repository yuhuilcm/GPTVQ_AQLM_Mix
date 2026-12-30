import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant import ROOT
from mix_quant.calib import load_corpus_ids
from mix_quant.engine import Recipe, make_quantizer, run_gptq_object
from mix_quant.layer_ops import build_kwargs_by_type, forward_layer_batches
from modelutils import find_layers
from gptq import GPTQ


def log_print(log_path, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log_path, "a") as f:
        f.write(line + "\n")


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


def save_atomic_bytes(path, write_fn):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write_fn(tmp)
    os.replace(tmp, path)


def build_splits(n_wiki_train, n_agent_train, n_wiki_sel, n_agent_sel, seed=2026):
    wiki, agent = load_corpus_ids()
    wo = list(range(wiki.shape[0]))
    ao = list(range(agent.shape[0]))
    random.Random(seed).shuffle(wo)
    random.Random(seed + 1).shuffle(ao)

    w_tr = wo[:n_wiki_train]
    w_sel = wo[n_wiki_train:n_wiki_train + n_wiki_sel]
    a_tr = ao[:n_agent_train]
    a_sel = ao[n_agent_train:n_agent_train + n_agent_sel]
    assert not (set(w_tr) & set(w_sel)) and not (set(a_tr) & set(a_sel))

    train_ids = torch.cat([wiki[w_tr], agent[a_tr]], dim=0).contiguous()
    sel_ids = torch.cat([wiki[w_sel], agent[a_sel]], dim=0).contiguous()
    meta = {
        "seed": seed,
        "n_wiki_train": n_wiki_train, "n_agent_train": n_agent_train,
        "n_wiki_sel": n_wiki_sel, "n_agent_sel": n_agent_sel,
        "n_train": int(train_ids.shape[0]), "n_sel": int(sel_ids.shape[0]),
        "w_tr_indices": w_tr, "w_sel_indices": w_sel,
        "a_tr_indices": a_tr, "a_sel_indices": a_sel,
        "train_sources": [f"wiki:{i}" for i in w_tr] + [f"agent:{i}" for i in a_tr],
        "sel_sources": [f"wiki:{i}" for i in w_sel] + [f"agent:{i}" for i in a_sel],
    }
    return train_ids, sel_ids, meta


def packed_to_export(layer_idx, name, packed):
    cbs = packed.codebooks.detach().float().cpu().contiguous()
    J, G, K, D = cbs.shape
    rows, cols = packed.out_features, packed.in_features
    rpg, cpg, bs = packed.rows_per_group, packed.columns_per_group, packed.scale_blocksize
    assert cpg == cols // J and rpg == rows // G and D == packed.vq_dim

    idx = packed.indices.detach().cpu().contiguous()
    assert idx.shape == (rows, cols // D) and int(idx.max()) < K
    bits = (K - 1).bit_length()
    if bits <= 4:
        assert (cols // D) % 2 == 0
        idx_out = idx[:, 0::2] | (idx[:, 1::2] << 4)
        pack_factor = 2
    else:
        idx_out = idx
        pack_factor = 1

    scales_compact = packed.scales.detach().float().cpu().contiguous()
    assert scales_compact.shape == (rows, cols // bs)

    key = f"model.language_model.layers.{layer_idx}.{name}"
    tensors = {
        key + ".vq_codebook": cbs,
        key + ".vq_indices": idx_out,
        key + ".vq_scales": scales_compact,
    }
    meta = {
        "in_features": int(cols),
        "out_features": int(rows),
        "rows_per_group": int(rpg),
        "columns_per_group": int(cpg),
        "vq_dim": int(D),
        "index_bits": int(bits),
        "n_centroids": int(K),
        "index_pack_factor": int(pack_factor),
        "scale_blocksize": int(bs),
    }

    # Independent cross-check using official vqexport_decode.py vectorized formula
    ref = packed.dequantize(device="cpu", dtype=torch.float32)
    P = cpg // D
    jj = torch.arange(cols // D) // P
    gg = torch.arange(rows) // rpg
    keys = ((jj[None, :] * G + gg[:, None]) * K + idx.long()).reshape(-1)
    w_cb = cbs.reshape(J * G * K, D)[keys].reshape(rows, cols)
    sc_exp = scales_compact.half().float()[:, torch.arange(cols) // bs]
    recon = w_cb * sc_exp
    assert torch.equal(recon, ref), f"export layout mismatch for layer {layer_idx} {name}"
    return tensors, meta, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fwd-batch-size", type=int, default=16)
    ap.add_argument("--n-wiki-train", type=int, default=128)
    ap.add_argument("--n-agent-train", type=int, default=128)
    ap.add_argument("--n-wiki-sel", type=int, default=32)
    ap.add_argument("--n-agent-sel", type=int, default=32)
    ap.add_argument("--refine-steps", type=int, default=32)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--min-free-gib", type=float, default=25.0)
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
        raise RuntimeError(f"Free GPU memory {free_gib:.2f} GiB < required {args.min_free_gib:.2f} GiB")

    recipe = Recipe(
        name="s16_csrefine_w3",
        wbits=3.0,
        vq_dim=2,
        groupsize=4096,
        columns_per_group=256,
        scale_blocksize=64,
        scale_n_bits=16,
        scale_norm="max",
        scale_domain="log",
        codebook_bitwidth=8,
        kmeans_iters=100,
        assignment_chunk_size=8192,
        kmeans_init_method="mahalanobis",
        include_m_step=True,
        percdamp=0.01,
        blocksize=128,
        hessian_weighted_lookups=True,
        refine_steps=args.refine_steps,
        refine_lr_c=0.004,
        refine_lr_s=0.02,
        reassign_rounds=0,
    )

    train_ids, sel_ids, split_meta = build_splits(
        args.n_wiki_train, args.n_agent_train, args.n_wiki_sel, args.n_agent_sel
    )
    n_tr, n_sel = train_ids.shape[0], sel_ids.shape[0]
    assert n_tr % args.fwd_batch_size == 0 and n_sel % args.fwd_batch_size == 0

    run_cfg = {
        "args": vars(args),
        "recipe": recipe.to_dict(),
        "split": {k: v for k, v in split_meta.items() if not k.endswith("_sources")},
    }
    cfg_path = work_dir / "run_config.json"
    if cfg_path.exists() and args.resume:
        old_cfg = json.loads(cfg_path.read_text())
        assert old_cfg == run_cfg, "Resume run_config mismatch with existing work_dir!"
    else:
        cfg_path.write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False))

    state_path = work_dir / "state_hidden.pt"
    start_li = args.start_layer
    train_in = sel_in = None
    total_start = time.time()
    elapsed_prior = 0.0

    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        start_li = st["next_layer"]
        train_in, sel_in = st["train_in"], st["sel_in"]
        elapsed_prior = float(st.get("elapsed_seconds", 0.0))
        log_print(log_path, f"Resuming from hidden-state checkpoint at layer {start_li} (elapsed prior {elapsed_prior/3600:.2f}h)")

    log_print(log_path, f"GPU mem free {free_gib:.2f} GiB. Loading model on CPU BF16 from {args.model_path} ...")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layers = text.layers
    ltypes = list(text.config.layer_types)
    log_print(log_path, f"Loaded model. Total layers={len(layers)}. Train={n_tr} sel={n_sel} fwd_bs={args.fwd_batch_size}")

    if train_in is None:
        text.embed_tokens = text.embed_tokens.to(dev)
        with torch.no_grad():
            train_in = torch.cat(
                [text.embed_tokens(train_ids[i:i + args.fwd_batch_size].to(dev)).cpu() for i in range(0, n_tr, args.fwd_batch_size)],
                dim=0,
            )
            sel_in = torch.cat(
                [text.embed_tokens(sel_ids[i:i + args.fwd_batch_size].to(dev)).cpu() for i in range(0, n_sel, args.fwd_batch_size)],
                dim=0,
            )
        text.embed_tokens = text.embed_tokens.cpu()
        torch.cuda.empty_cache()
        log_print(log_path, f"Computed initial embeddings: train_in={tuple(train_in.shape)} sel_in={tuple(sel_in.shape)}")

    kwargs_map = build_kwargs_by_type(text, args.fwd_batch_size, 2048, dev)
    end_layer = min(len(layers), args.start_layer + args.num_layers)

    for li in range(start_li, end_layer):
        lt = ltypes[li]
        lkw = kwargs_map[lt]
        t_layer = time.time()
        layer = layers[li].to(dev)
        layer.eval()
        full = find_layers(layer)
        groups = group_names_for_layer(layer, full)
        export_tensors, export_metas, module_records = {}, {}, []
        torch.cuda.reset_peak_memory_stats(dev)
        log_print(log_path, f"=== Layer {li} ({lt}), modules={len(full)}, groups={groups} ===")

        for gi, names in enumerate(groups):
            t_grp = time.time()
            subset = {n: full[n] for n in names}
            g_tr, g_sel = {}, {}
            for n in names:
                for dct in (g_tr, g_sel):
                    g = GPTQ(subset[n])
                    g.quantizer = make_quantizer(recipe)
                    g.quantizer.configure(recipe.wbits, perchannel=True, sym=False, mse=False)
                    dct[n] = g

            active = {"d": g_tr}
            handles = []
            for n in names:
                def mk(n=n):
                    def fn(module, inp, out):
                        cur = active["d"][n]
                        cur.add_batch(inp[0].data, out.data)
                    return fn
                handles.append(subset[n].register_forward_hook(mk()))

            try:
                with torch.no_grad():
                    for b0 in range(0, n_tr, args.fwd_batch_size):
                        xb = train_in[b0:b0 + args.fwd_batch_size].to(dev)
                        _ = layer(xb, **lkw)
                    active["d"] = g_sel
                    for b0 in range(0, n_sel, args.fwd_batch_size):
                        xb = sel_in[b0:b0 + args.fwd_batch_size].to(dev)
                        _ = layer(xb, **lkw)
            finally:
                for h in handles:
                    h.remove()

            h_sel_cpu = {n: g_sel[n].H.detach().cpu().clone() for n in names}
            for gs in g_sel.values():
                gs.H = None
            del g_sel

            grp_t_h = time.time() - t_grp
            log_print(log_path, f"  group {gi} H collected in {grp_t_h:.1f}s (peak alloc {torch.cuda.max_memory_allocated(dev)/2**30:.2f} GiB)")

            for n in names:
                t_m = time.time()
                packed, _orig_w, info = run_gptq_object(
                    g_tr[n], h_sel_cpu[n], recipe, dev,
                    log=lambda s, lp=log_path: log_print(lp, "    " + s),
                )
                _orig_w = None
                t_m_done = time.time()
                tensors, meta, key = packed_to_export(li, n, packed)
                export_tensors.update(tensors)
                export_metas[key] = meta
                rec = {
                    "module": n,
                    "module_seconds": t_m_done - t_m,
                    "gptq_seconds": info.get("gptq_seconds"),
                    "refine_seconds": info.get("refine_seconds"),
                    "best_step": info.get("best_step"),
                    "best_train_rel_mse": info.get("best_train_rel_mse"),
                    "best_sel_rel_mse": info.get("best_sel_rel_mse"),
                }
                module_records.append(rec)
                log_print(
                    log_path,
                    f"  L{li} {n} done in {rec['module_seconds']:.1f}s "
                    f"(gptq {info.get('gptq_seconds'):.1f}s, refine {info.get('refine_seconds', 0):.1f}s, "
                    f"best_step={info.get('best_step')}, train_rel={info.get('best_train_rel_mse'):.4e}, "
                    f"sel_rel={info.get('best_sel_rel_mse'):.4e})",
                )
                del packed, tensors
                torch.cuda.empty_cache()

            del g_tr, h_sel_cpu
            torch.cuda.empty_cache()

        train_in = forward_layer_batches(layer, train_in, lkw, args.fwd_batch_size, dev, store_out=True)
        sel_in = forward_layer_batches(layer, sel_in, lkw, args.fwd_batch_size, dev, store_out=True)
        layer.to("cpu")
        del full, subset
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
        log_print(log_path, f"Layer {li} complete: quant+prop+export {layer_sec:.1f}s, total elapsed {(elapsed_prior + time.time() - total_start)/3600:.3f} h")

        next_li = li + 1
        if next_li % args.ckpt_every == 0 or next_li == end_layer:
            st_obj = {
                "next_layer": next_li,
                "train_in": train_in,
                "sel_in": sel_in,
                "elapsed_seconds": elapsed_prior + (time.time() - total_start),
            }
            save_atomic_bytes(state_path, lambda p: torch.save(st_obj, p))

    total_sec = elapsed_prior + (time.time() - total_start)
    log_print(log_path, f"All target layers [{start_li}, {end_layer}) done. Quant total seconds={total_sec:.1f} ({total_sec/3600:.3f} h).")
    (work_dir / "QUANT_DONE.json").write_text(json.dumps({"quant_seconds": total_sec, "layers": [start_li, end_layer]}, indent=2))


if __name__ == "__main__":
    main()
