# Copyright (c) 2024 Qualcomm Technologies, Inc.
# All Rights Reserved.

# Code adapted from https://github.com/IST-DASLab/gptq
# Copyright 2022 IST-DASLab, Licensed under the Apache License, Version 2.0
# License is provided for attribution purposes only, Not a Contribution

# Qwen3.8-27B (Qwen3_5ForConditionalGeneration) adaptation.
# Quantizes all nn.Linear layers of the language model (full-attention layers:
# q/k/v/o_proj; linear-attention (Gated DeltaNet) layers: in_proj_qkv/z/b/a,
# out_proj; MLP: gate/up/down_proj). The following stay in full precision:
#   - linear_attn.conv1d (short conv), A_log, dt_bias (not nn.Linear)
#   - all norm layers, q_norm/k_norm
#   - embed_tokens, lm_head
#   - vision tower (model.visual.*) and MTP module (mtp.*)

import os
import time

import torch
import torch.nn as nn

import transformers

from gptq import *
from modelutils import *
from quant import *
from vq_quant import *


if not hasattr(transformers, "Conv1D"):
    # transformers>=5 removed transformers.Conv1D; gptq.py only uses it in
    # isinstance checks, so a dummy type keeps that code path inert.
    class Conv1D:  # noqa: D101
        pass

    transformers.Conv1D = Conv1D


def get_qwen(model_path):
    from transformers import AutoModelForCausalLM

    def skip(*_, **__):
        pass

    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip

    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto")
    model.seqlen = 2048
    return model


def get_text_model(model):
    """Return the text backbone (has embed_tokens / layers / norm).

    Qwen3_5ForConditionalGeneration wraps a Qwen3_5Model whose text tower lives
    under `language_model`; text-only Qwen models expose the modules directly.
    """
    inner = model.model
    return inner.language_model if hasattr(inner, "language_model") else inner


def _export_module_tensors(layer_idx, name, g, weight, args):
    """Pack one quantized module into reference-export-style tensors.

    Returns (tensors dict, meta dict). Reconstruction:
        W[r, c:c+D] = codebook[c//cpg, r//rpg, I[r, c//D], :] * scales[r, c//bs]
    """
    rows, cols = weight.shape
    q = g.quantizer
    centroids = torch.stack(list(q.all_centroids), dim=0)  # J x G x K x D
    J, G, K, D = centroids.shape
    rpg = rows // G
    cpg = cols // J
    bs = args.vq_scaling_blocksize
    pairs_per_group = cols // D // J
    assert pairs_per_group == len(g.assignments[0])
    assert weight.is_cuda or weight.is_cpu

    idx = torch.empty((rows, cols // D), dtype=torch.uint8)
    for j in range(J):
        for p in range(pairs_per_group):
            a = g.assignments[j][p]  # G x rpg (Long, on GPU)
            idx[:, j * pairs_per_group + p].view(G, rpg).copy_(
                a.to(idx.device, dtype=torch.uint8)
            )

    scales_full = g.vq_scales  # rows x cols, None when VQ scaling is disabled
    if scales_full is not None:
        scales = scales_full[:, ::bs].contiguous()  # rows x cols//bs
    else:
        scales = None

    bits = K.bit_length() - 1
    if bits <= 4:
        # pack two 4-bit indices per byte along in_features (first in low bits)
        assert (cols // D) % 2 == 0
        idx_out = idx[:, 0::2] | (idx[:, 1::2] << 4)
        pack_factor = 2
    else:
        idx_out = idx
        pack_factor = 1

    key = "model.language_model.layers.%d.%s" % (layer_idx, name)
    tensors = {
        key + ".vq_codebook": centroids.float().cpu(),
        key + ".vq_indices": idx_out,
    }
    if scales is not None:
        tensors[key + ".vq_scales"] = scales.float().cpu()
    meta = {
        "in_features": cols,
        "out_features": rows,
        "rows_per_group": rpg,
        "columns_per_group": cpg,
        "vq_dim": D,
        "index_bits": bits,
        "n_centroids": K,
        "index_pack_factor": pack_factor,
        "scale_blocksize": bs if scales is not None else -1,
    }
    return tensors, meta


def _write_layer_export(export_dir, layer_idx, tensors, metas, args):
    import json

    os.makedirs(export_dir, exist_ok=True)
    from safetensors.torch import save_file

    shard = os.path.join(export_dir, "layers_%04d.safetensors" % layer_idx)
    save_file(tensors, shard, metadata={"format": "pt"})
    with open(os.path.join(export_dir, "layers_%04d.json" % layer_idx), "w") as f:
        json.dump(metas, f)
    print(f"exported layer {layer_idx} -> {shard} ({len(tensors)} tensors)")


@torch.no_grad()
def qwen_sequential(model, dataloader, dev, args):
    print("Starting ...")

    text = get_text_model(model)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    layers = text.layers

    text.embed_tokens = text.embed_tokens.to(dev)
    text.norm = text.norm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs["position_ids"]
            cache["kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    text.embed_tokens = text.embed_tokens.cpu()
    text.norm = text.norm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]
    layer_kwargs = cache["kwargs"]

    if args.use_vq:
        QClass = lambda: VQQuantizer(
            vq_dim=args.vq_dim,
            columns_per_group=args.columns_per_group,
            vq_scaling_blocksize=args.vq_scaling_blocksize,
            vq_scaling_norm=args.vq_scaling_norm,
            vq_scaling_n_bits=args.vq_scaling_n_bits,
            vq_scaling_domain=args.vq_scaling_domain,
            kmeans_init_method=args.kmeans_init_method,
            assignment_chunk_size=args.assignment_chunk_size,
            kmeans_iters=args.kmeans_iters,
            codebook_bitwidth=args.codebook_bitwidth,
            quantize_per_codebook=args.quantize_per_codebook,
            quantize_during_kmeans=args.quantize_during_kmeans,
            n_subsample=args.kpp_n_subsample,
        )
    else:
        QClass = Quantizer

    print("Ready.")

    quantizers = {}
    for i in range(len(layers)):
        layer = layers[i].to(dev)
        full = find_layers(layer)

        if args.true_sequential:
            names = set(full.keys())
            if any(n.startswith("linear_attn.") for n in names):
                # Gated DeltaNet (linear attention) block
                sequential = [
                    [
                        "linear_attn.in_proj_qkv",
                        "linear_attn.in_proj_z",
                        "linear_attn.in_proj_b",
                        "linear_attn.in_proj_a",
                    ],
                    ["linear_attn.out_proj"],
                    ["mlp.up_proj", "mlp.gate_proj"],
                    ["mlp.down_proj"],
                ]
            else:
                sequential = [
                    ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                    ["self_attn.o_proj"],
                    ["mlp.up_proj", "mlp.gate_proj"],
                    ["mlp.down_proj"],
                ]
        else:
            sequential = [
                [n for n in full.keys() if not n.startswith(args.skip_prefixes)]
            ]

        for names in sequential:

            subset = {n: full[n] for n in names}

            gptq = {}
            for name in subset:
                gptq[name] = GPTQ(subset[name])
                gptq[name].quantizer = QClass()
                gptq[name].quantizer.configure(args.wbits, perchannel=True, sym=args.sym, mse=False)

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data, out.data)

                return tmp

            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]
            for h in handles:
                h.remove()

            for name in subset:
                print(i, name)
                print("Quantizing ...")
                gptq[name].fasterquant(
                    percdamp=args.percdamp,
                    groupsize=args.groupsize,
                    actorder=args.act_order,
                    static_groups=args.static_groups,
                    include_m_step=args.include_m_step,
                    use_vq=args.use_vq,
                    svd_rank=args.svd_rank,
                    hessian_weighted_lookups=args.hessian_weighted_lookups,
                    only_init_kmeans=args.only_init_kmeans,
                    vq_train_metric=args.vq_train_metric,
                    vq_assign_metric=args.vq_assign_metric,
                    vq_metric_eps=args.vq_metric_eps,
                )
                quantizers["model.language_model.layers.%d.%s" % (i, name)] = gptq[
                    name
                ].quantizer
                gptq[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]

        layers[i] = layer.cpu()
        del layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

    return quantizers


@torch.no_grad()
def qwen_eval(model, testenc, dev, no_quant, args):
    print("Evaluating ...")

    text = get_text_model(model)

    testenc = testenc.input_ids
    if args.eval_samples > 0:
        testenc = testenc[:, : args.eval_samples * model.seqlen]
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = text.layers

    text.embed_tokens = text.embed_tokens.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            cache["position_ids"] = kwargs["position_ids"]
            cache["kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    text.embed_tokens = text.embed_tokens.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    layer_kwargs = cache["kwargs"]

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        if args.nearest and not no_quant:
            subset = {
                n: m
                for n, m in find_layers(layer).items()
                if not n.startswith(args.skip_prefixes)
            }
            for name in subset:
                quantizer = Quantizer()
                quantizer.configure(args.wbits, perchannel=True, sym=args.sym, mse=False)
                W = subset[name].weight.data
                orig_shape = W.shape
                if args.groupsize > -1:
                    W = W.view(-1, args.groupsize)

                quantizer.find_params(W, weight=True)
                subset[name].weight.data = (
                    quantize(W, quantizer.scale, quantizer.zero, quantizer.maxq)
                    .to(next(iter(layer.parameters())).dtype)
                    .view(orig_shape)
                )

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if text.norm is not None:
        text.norm = text.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if text.norm is not None:
            hidden_states = text.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(ppl.item())

    model.config.use_cache = use_cache


def _move_kwargs(kwargs, dev):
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


@torch.no_grad()
def _replicate_layer(layer, devs):
    import copy

    replicas = [layer.to(devs[0])]
    for d in devs[1:]:
        replicas.append(copy.deepcopy(layer).to(d))
    return replicas


@torch.no_grad()
def _free_replicas(replicas):
    for r in replicas[1:]:
        del r
    replicas[0].to("cpu")
    torch.cuda.empty_cache()


@torch.no_grad()
def _layer_forward_parallel(replicas, inps, outs, kwargs, devs):
    """outs[j] = replica(layer)(inps[j]) with samples round-robined over devs."""
    ndev = len(devs)
    for j in range(inps.shape[0]):
        k = j % ndev
        outs[j] = replicas[k](inps[j].unsqueeze(0).to(devs[k]), **_move_kwargs(kwargs, devs[k]))[
            0
        ].to(inps.device)


@torch.no_grad()
def qwen_sequential_multi(model, dataloader, devs, args, start_layer=0, checkpoint_dir=None):
    """Multi-GPU variant of qwen_sequential.

    Layer i+1 depends on layer i, so layers stay sequential. Within a layer:
      - Hessian collection: the layer is replicated on all GPUs and the
        calibration samples are split across them; per-GPU Hessians are merged
        with the exact weighting N_d / N_tot (each worker's H is an exact
        running sum, see GPTQ.add_batch).
      - Quantization: the (independent) per-module GPTQ problems are distributed
        round-robin over the GPUs.
      - Output recompute: same replication/round-robin as Hessian collection.

    start_layer > 0 resumes from a checkpoint whose first `start_layer` decoder
    layers are already quantized. Every 16 finished layers the (partially)
    quantized model is saved to checkpoint_dir together with a meta file so an
    interrupted run can be resumed (``--resume``).
    """
    import copy
    import json

    print(f"Multi-GPU mode over {len(devs)} devices")

    text = get_text_model(model)
    main = devs[0]

    use_cache = model.config.use_cache
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    layers = text.layers

    text.embed_tokens = text.embed_tokens.to(main)
    text.norm = text.norm.to(main)
    # On resume the capture forward below executes layers [0, start_layer)
    # before hitting the Catcher. Materializing all of them on `main` at once
    # needs start_layer * layer_size GPU memory and OOMs for start_layer >~32
    # on 32GB cards, so stream them to `main` one at a time instead.
    class _StreamToDev(nn.Module):
        def __init__(self, module, dev):
            super().__init__()
            self.module = module
            self.dev = dev

        def forward(self, *args, **kwargs):
            self.module.to(self.dev)
            out = self.module(*args, **kwargs)
            self.module.to("cpu")
            return out

    for i in range(start_layer):
        layers[i] = _StreamToDev(layers[i], main)
    layers[start_layer] = layers[start_layer].to(main)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=main
    )
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["kwargs"] = kwargs
            raise ValueError

    layers[start_layer] = Catcher(layers[start_layer])
    for batch in dataloader:
        try:
            model(batch[0].to(main))
        except ValueError:
            pass
    layers[start_layer] = layers[start_layer].module

    layers[start_layer] = layers[start_layer].cpu()
    for i in range(start_layer):
        layers[i] = layers[i].module
    text.embed_tokens = text.embed_tokens.cpu()
    text.norm = text.norm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    layer_kwargs = cache["kwargs"]
    ndev = len(devs)

    if args.use_vq:
        QClass = lambda: VQQuantizer(
            vq_dim=args.vq_dim,
            columns_per_group=args.columns_per_group,
            vq_scaling_blocksize=args.vq_scaling_blocksize,
            vq_scaling_norm=args.vq_scaling_norm,
            vq_scaling_n_bits=args.vq_scaling_n_bits,
            vq_scaling_domain=args.vq_scaling_domain,
            kmeans_init_method=args.kmeans_init_method,
            assignment_chunk_size=args.assignment_chunk_size,
            kmeans_iters=args.kmeans_iters,
            codebook_bitwidth=args.codebook_bitwidth,
            quantize_per_codebook=args.quantize_per_codebook,
            quantize_during_kmeans=args.quantize_during_kmeans,
            n_subsample=args.kpp_n_subsample,
        )
    else:
        QClass = Quantizer

    print("Ready.")

    quantizers = {}
    export_tensors, export_metas = {}, {}
    for i in range(start_layer, len(layers)):
        layer = layers[i]
        full = find_layers(layer)
        names = [
            n for n in full.keys() if not n.startswith(args.skip_prefixes)
        ]

        # ---- Phase A: Hessian collection, samples split across GPUs ----
        replicas = _replicate_layer(layer, devs)
        workers = []
        for k in range(ndev):
            w = {}
            mods = dict(replicas[k].named_modules())
            for name in names:
                w[name] = GPTQ(mods[name])
                w[name].quantizer = QClass()
                w[name].quantizer.configure(
                    args.wbits, perchannel=True, sym=args.sym, mse=False
                )
            workers.append(w)

        def add_batch(g):
            def tmp(_, inp, out):
                g.add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for k in range(ndev):
            mods = dict(replicas[k].named_modules())
            for name in names:
                handles.append(mods[name].register_forward_hook(add_batch(workers[k][name])))
        for j in range(args.nsamples):
            k = j % ndev
            replicas[k](inps[j].unsqueeze(0).to(devs[k]), **_move_kwargs(layer_kwargs, devs[k]))
        for h in handles:
            h.remove()

        # ---- merge Hessians with exact weighting ----
        gptq = {}
        ns_tot = sum(workers[k][names[0]].nsamples for k in range(ndev))
        for name in names:
            H_tot = None
            for k in range(ndev):
                w = workers[k][name]
                if w.nsamples == 0:
                    continue
                Hk = w.H.to(main) * (w.nsamples / ns_tot)
                H_tot = Hk if H_tot is None else H_tot + Hk
            g = GPTQ(full[name])  # module still on CPU; moved to GPU in phase B
            g.quantizer = workers[0][name].quantizer
            g.H = H_tot
            g.nsamples = ns_tot
            gptq[name] = g
            for k in range(ndev):
                workers[k][name].H = None
        _free_replicas(replicas)

        # ---- Phase B: distribute quantization round-robin over GPUs ----
        for j, name in enumerate(names):
            d = devs[j % ndev]
            print(i, name, "->", d)
            full[name].to(d)
            g = gptq[name]
            g.layer = full[name]
            g.dev = d
            g.H = g.H.to(d)
            g.fasterquant(
                percdamp=args.percdamp,
                groupsize=args.groupsize,
                actorder=args.act_order,
                static_groups=args.static_groups,
                include_m_step=args.include_m_step,
                use_vq=args.use_vq,
                svd_rank=args.svd_rank,
                hessian_weighted_lookups=args.hessian_weighted_lookups,
                only_init_kmeans=args.only_init_kmeans,
                vq_train_metric=args.vq_train_metric,
                vq_assign_metric=args.vq_assign_metric,
                vq_metric_eps=args.vq_metric_eps,
            )
            quantizers["model.language_model.layers.%d.%s" % (i, name)] = g.quantizer
            g.free()
            full[name].to("cpu")
            if args.export_dir is not None:
                t, m = _export_module_tensors(i, name, g, full[name].weight.data, args)
                export_tensors.update(t)
                export_metas["model.language_model.layers.%d.%s" % (i, name)] = m

        # ---- Phase C: recompute outputs with the quantized layer ----
        replicas = _replicate_layer(layer, devs)
        _layer_forward_parallel(replicas, inps, outs, layer_kwargs, devs)
        _free_replicas(replicas)

        layers[i] = layer.cpu()
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps

        if checkpoint_dir is not None and ((i + 1) % 8 == 0 or i == len(layers) - 1):
            os.makedirs(checkpoint_dir, exist_ok=True)
            print(f"Saving checkpoint after layer {i + 1} to {checkpoint_dir}")
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
            with open(os.path.join(checkpoint_dir, "quant_meta.json"), "w") as f:
                json.dump({"next_layer": i + 1}, f)

        if args.export_dir is not None:
            _write_layer_export(args.export_dir, i, export_tensors, export_metas, args)
            export_tensors, export_metas = {}, {}

    model.config.use_cache = use_cache

    return quantizers


@torch.no_grad()
def qwen_eval_multi(model, testenc, devs, no_quant, args):
    print("Evaluating (multi-GPU) ...")

    text = get_text_model(model)
    main = devs[0]

    testenc = testenc.input_ids
    if args.eval_samples > 0:
        testenc = testenc[:, : args.eval_samples * model.seqlen]
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = text.layers

    text.embed_tokens = text.embed_tokens.to(main)
    layers[0] = layers[0].to(main)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=main)
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(main)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    text.embed_tokens = text.embed_tokens.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    layer_kwargs = cache["kwargs"]

    for i in range(len(layers)):
        print(i)
        layer = layers[i]

        if args.nearest and not no_quant:
            layer_m = layer.to(main)
            subset = find_layers(layer_m)
            for name in subset:
                quantizer = Quantizer()
                quantizer.configure(args.wbits, perchannel=True, sym=args.sym, mse=False)
                W = subset[name].weight.data
                orig_shape = W.shape
                if args.groupsize > -1:
                    W = W.view(-1, args.groupsize)

                quantizer.find_params(W, weight=True)
                subset[name].weight.data = (
                    quantize(W, quantizer.scale, quantizer.zero, quantizer.maxq)
                    .to(next(iter(layer_m.parameters())).dtype)
                    .view(orig_shape)
                )
            layer = layer_m.cpu()

        replicas = _replicate_layer(layer, devs)
        _layer_forward_parallel(replicas, inps, outs, layer_kwargs, devs)
        _free_replicas(replicas)
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if text.norm is not None:
        text.norm = text.norm.to(main)
    model.lm_head = model.lm_head.to(main)

    testenc = testenc.to(main)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if text.norm is not None:
            hidden_states = text.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(ppl.item())

    model.config.use_cache = use_cache


if __name__ == "__main__":
    import argparse
    from datautils import *

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        type=str,
        help="Qwen3.8 model to load; pass location of huggingface converted checkpoint.",
    )
    parser.add_argument(
        "dataset",
        type=str,
        choices=["wikitext2", "ptb", "c4", "agentcal"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for sampling the calibration data."
    )
    parser.add_argument(
        "--nsamples", type=int, default=128, help="Number of calibration data samples."
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Percent of the average Hessian diagonal to use for dampening.",
    )
    parser.add_argument("--nearest", action="store_true", help="Whether to run the RTN baseline.")
    parser.add_argument(
        "--wbits",
        type=float,
        default=16,
        help="#bits to use for quantization; use 16 for evaluating base model.",
    )
    parser.add_argument(
        "--groupsize",
        type=int,
        default=-1,
        help="Groupsize to use for quantization; default uses full row.",
    )
    parser.add_argument(
        "--sym", action="store_true", help="Whether to perform symmetric quantization."
    )
    parser.add_argument(
        "--save", type=str, default="", help="Save quantized checkpoint under this name."
    )
    parser.add_argument(
        "--new-eval", action="store_true", help="Whether to use the new PTB and C4 eval."
    )
    parser.add_argument(
        "--no-quant", action="store_true", help="If set, run FP16 model without quantization"
    )
    parser.add_argument(
        "--act-order",
        action="store_true",
        help="Whether to apply the activation order GPTQ heuristic",
    )
    parser.add_argument(
        "--true-sequential", action="store_true", help="Whether to run in true sequential model."
    )
    parser.add_argument(
        "--static-groups",
        action="store_true",
        help="Whether to use static groups; recommended when using `--actorder` for more efficient inference.",
    )
    parser.add_argument(
        "--use-vq", action="store_true", help="If set, use VQ (multi-dim non-uniform) quantization"
    )
    parser.add_argument("--vq-dim", type=int, default=2, help="Dimensionality of VQ (if using)")
    parser.add_argument(
        "--vq-scaling-blocksize", type=int, default=-1, help="VQ scaling block size"
    )

    parser.add_argument("--vq-scaling-n-bits", type=int, default=4, help="VQ scaling bit-width")

    parser.add_argument("--vq-scaling-norm", type=str, default="max", help="VQ scaling norm")
    parser.add_argument(
        "--vq-scaling-domain",
        type=str,
        default="log",
        choices=["log", "linear"],
        help="VQ scaling domain",
    )

    parser.add_argument(
        "--include-m-step",
        action="store_true",
        help="If set, perform an M-step (centroid updating) after GPTQ with VQ",
    )
    parser.add_argument(
        "--columns-per-group",
        type=int,
        default=None,
        help="For group-/blockwise quant: force number of columns each group spans (rest is absorbed in rows)",
    )
    parser.add_argument(
        "--kmeans-init-method",
        type=str,
        default="cdf",
        choices=["cdf", "kpp", "mahalanobis"],
        help="init method for Kmeans",
    )
    parser.add_argument(
        "--assignment-chunk-size",
        type=int,
        default=None,
        help="Chunk assignment step for better memory management",
    )
    parser.add_argument("--kmeans-iters", type=int, default=10)
    parser.add_argument(
        "--codebook-bitwidth", type=int, default=None, help="Bitwidth for codebook quantization"
    )
    parser.add_argument(
        "--quantize-per-codebook",
        action="store_true",
        default=False,
        help="Quantize codebooks individually (more overhead) or per column block",
    )
    parser.add_argument(
        "--quantize-during-kmeans",
        action="store_true",
        default=False,
        help="Quantize codebooks after every M-step. If not set: only quantize after k-means",
    )
    parser.add_argument("--kpp-n-subsample", type=int, default=10000)
    parser.add_argument("--svd-rank", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save model in")
    parser.add_argument("--hessian-weighted-lookups", action="store_true", default=False)
    parser.add_argument("--only-init-kmeans", action="store_true", default=False)
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of GPUs to use in parallel (layer-sequential, intra-layer parallel)",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=0,
        help="If > 0, only evaluate on this many samples of the test set",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from this checkpoint dir (contains quant_meta.json); overrides --model",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=None,
        help="If set, per-module VQ codebooks/indices/scales are exported (reference format)",
    )
    parser.add_argument(
        "--vq-train-metric",
        type=str,
        default="original",
        choices=["original", "none", "rdiag2"],
        help="Distance weighting for codebook training (E and M steps)",
    )
    parser.add_argument(
        "--vq-assign-metric",
        type=str,
        default="original",
        choices=["original", "none", "rdiag2"],
        help="Distance weighting for the final online index assignment",
    )
    parser.add_argument(
        "--vq-metric-eps",
        type=float,
        default=1e-12,
        help="Numerical floor for R_jj^2 in the rdiag2 metric",
    )
    parser.add_argument(
        "--skip-modules",
        type=str,
        default="",
        help="Comma-separated module name prefixes to keep in full precision (e.g. 'linear_attn.')",
    )

    args = parser.parse_args()

    if not args.use_vq:
        args.wbits = int(args.wbits)

    import math

    if not math.isfinite(args.vq_metric_eps) or args.vq_metric_eps <= 0:
        parser.error("--vq-metric-eps must be finite and positive")
    if "rdiag2" in (args.vq_train_metric, args.vq_assign_metric):
        if args.vq_scaling_blocksize > 0:
            parser.error(
                "The rdiag2 experiment requires VQ scaling to be disabled "
                "(--vq-scaling-blocksize -1)."
            )
    if (
        args.use_vq
        and args.vq_train_metric == "rdiag2"
        and args.kmeans_init_method == "cdf"
    ):
        parser.error("--vq-train-metric rdiag2 requires mahalanobis or kpp init")

    args.skip_prefixes = tuple(p for p in args.skip_modules.split(",") if p)

    devs = [torch.device(f"cuda:{i}") for i in range(args.parallel)]

    start_layer = 0
    checkpoint_dir = None
    model_path = args.model
    if args.parallel > 1 and args.output_dir is not None:
        checkpoint_dir = args.output_dir.rstrip("/") + "-ckpt"
    if args.resume is not None:
        import json

        with open(os.path.join(args.resume, "quant_meta.json")) as f:
            start_layer = json.load(f)["next_layer"]
        model_path = args.resume
        checkpoint_dir = args.resume
        print(f"Resuming from layer {start_layer} (checkpoint: {args.resume})")

    model = get_qwen(model_path)
    model.eval()

    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )

    if args.wbits < 16 and not args.nearest and not args.no_quant:
        tick = time.time()
        if args.parallel > 1:
            quantizers = qwen_sequential_multi(
                model, dataloader, devs, args,
                start_layer=start_layer, checkpoint_dir=checkpoint_dir,
            )
        else:
            quantizers = qwen_sequential(model, dataloader, DEV, args)
        print(time.time() - tick)

    datasets = ["wikitext2"]
    if args.new_eval:
        datasets = ["wikitext2", "ptb-new", "c4-new"]
    for dataset in datasets:
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print(dataset)
        if args.parallel > 1:
            qwen_eval_multi(model, testloader, devs, no_quant=args.no_quant, args=args)
        else:
            qwen_eval(model, testloader, DEV, no_quant=args.no_quant, args=args)

    if args.output_dir is not None:
        from transformers import AutoTokenizer

        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(args.output_dir, safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Saved quantized model to {args.output_dir}")
