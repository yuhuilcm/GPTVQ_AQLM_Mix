import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from mix_quant import ROOT
from mix_quant.calib import calibration_splits, WIKI_TRAIN_PT, AGENT_TRAIN_PT
from gptq import GPTQ
from modelutils import find_layers

TARGETS = [
    (0, "linear_attn.in_proj_qkv"),
    (0, "mlp.down_proj"),
    (3, "self_attn.o_proj"),
]


def get_text(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def to_dev(v, dev):
    if torch.is_tensor(v):
        return v.to(dev)
    if isinstance(v, tuple):
        return tuple(to_dev(x, dev) for x in v)
    if isinstance(v, list):
        return [to_dev(x, dev) for x in v]
    return v


class StreamLayer(nn.Module):
    def __init__(self, module, dev):
        super().__init__()
        self.module = module
        self.dev = dev

    def forward(self, hidden_states, **kwargs):
        self.module.to(self.dev)
        kw = {k: to_dev(v, self.dev) for k, v in kwargs.items()}
        out = self.module(hidden_states.to(self.dev), **kw)
        out = out[0] if isinstance(out, tuple) else out
        out_cpu = out.to("cpu")
        self.module.to("cpu")
        return out_cpu.to(self.dev)


class StopLayer(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        raise ValueError("stop_capture_layers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--out-dir", default=str(ROOT / "cache" / "module_hessians"))
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        print("Manifest already exists, nothing to do:", manifest_path)
        return

    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"Device free memory at start: {free_b/2**30:.2f} GiB / {total_b/2**30:.2f} GiB", flush=True)
    if free_b < 7 * 2**30:
        raise RuntimeError(f"Too little free GPU memory on selected device: {free_b/2**30:.2f} GiB")

    _, report, _, _ = calibration_splits()
    sp = report["split_meta"]
    wiki_all = torch.load(WIKI_TRAIN_PT, weights_only=True)
    agent_all = torch.load(AGENT_TRAIN_PT, weights_only=True)
    groups = {
        "w_tr128": wiki_all[sp["w_tr"][:128]],
        "w_tr64": wiki_all[sp["w_tr"][:64]],
        "a_tr128": agent_all[sp["a_tr"][:128]],
        "a_tr64": agent_all[sp["a_tr"][:64]],
        "sel_w16": report["sel_wiki_ids"],
        "sel_a16": report["sel_agent_ids"],
        "rep_w32": report["report_wiki_ids"],
        "rep_a32": report["report_agent_ids"],
    }

    t0 = time.time()
    print("Loading model on CPU ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layers = text.layers
    dev = torch.device(args.device)
    max_target = max(li for li, _ in TARGETS)

    # Save original target weights on CPU.
    modules_info = {}
    for li, name in TARGETS:
        full = find_layers(layers[li])
        w = full[name].weight.data.detach().float().cpu().clone()
        key = f"L{li}__{name.replace('.', '_')}"
        torch.save(w, out_dir / f"{key}__W.pt")
        modules_info[key] = dict(layer_idx=li, name=name, shape=list(w.shape))
        print("Saved weight", key, tuple(w.shape), flush=True)

    # Wrap layers 0..max_target with streamers; layer max_target+1 with stopper.
    streamers = {}
    orig_layers = {}
    for i in range(max_target + 1):
        orig_layers[i] = layers[i]
        st = StreamLayer(layers[i], dev)
        streamers[i] = st
        layers[i] = st
    orig_next = layers[max_target + 1]
    layers[max_target + 1] = StopLayer(orig_next)

    try:
        for gname, ids_cpu in groups.items():
            print(f"Group {gname}: {ids_cpu.shape} forward ...", flush=True)
            accs = {}
            handles = []
            sample_inp = {}

            for li, name in TARGETS:
                full = find_layers(orig_layers[li])
                g = GPTQ(full[name])
                g.H = g.H.to(dev)
                g.dev = dev
                accs[f"{li}:{name}"] = g

                def hook_fn(g=g):
                    def fn(mod, inp, out):
                        g.add_batch(inp[0].data, out.data)
                    return fn

                handles.append(full[name].register_forward_hook(hook_fn()))

            if gname == "rep_w32":
                for li, name in TARGETS:
                    full = find_layers(orig_layers[li])

                    def pre_fn(li=li, name=name):
                        def fn(mod, inp):
                            k = f"{li}:{name}"
                            if k not in sample_inp:
                                sample_inp[k] = inp[0].detach().to(dev)
                        return fn
                    handles.append(full[name].register_forward_pre_hook(pre_fn()))

            assert ids_cpu.shape[0] % args.batch_size == 0
            n_batches = ids_cpu.shape[0] // args.batch_size
            t1 = time.time()
            with torch.no_grad():
                for b in range(n_batches):
                    batch_ids = ids_cpu[b * args.batch_size:(b + 1) * args.batch_size]
                    emb_cpu = text.embed_tokens(batch_ids)  # CPU lookup
                    try:
                        text(inputs_embeds=emb_cpu.to(dev), use_cache=False)
                    except ValueError as e:
                        if "stop_capture_layers" not in str(e):
                            raise
            torch.cuda.synchronize()
            for h in handles:
                h.remove()

            for li, name in TARGETS:
                sub = f"{li}:{name}"
                H = accs[sub].H.detach().cpu()
                key = f"L{li}__{name.replace('.', '_')}"
                torch.save(H, out_dir / f"{key}__H_{gname}.pt")
                accs[sub].H = None
                if gname == "rep_w32" and sub in sample_inp:
                    x = sample_inp[sub]  # first batch [B,T,C] on dev
                    W = torch.load(out_dir / f"{key}__W.pt", weights_only=True).to(dev)
                    X = x[0].float()
                    torch.manual_seed(0)
                    Ew = torch.randn_like(W) * W.std()
                    Hsub = H.to(dev)
                    ratio = (((Ew @ Hsub) * Ew).sum().item()) / (((X @ Ew.t()) ** 2).sum().item())
                    modules_info[key]["hessian_to_activation_sqerr_ratio"] = ratio
                    print(f"  {key}: Hessian/act squared-error factor={ratio:.6f}", flush=True)
                    del W, X, Ew, Hsub

            print(f"  group {gname} done in {time.time()-t1:.1f}s, GPU free {torch.cuda.mem_get_info(0)[0]/2**30:.2f} GiB", flush=True)
            del accs
            torch.cuda.empty_cache()
    finally:
        for i in range(max_target + 1):
            layers[i] = orig_layers[i]
        torch.cuda.empty_cache()

    # Combine H_train_mix and H_sel on CPU, then rename canonical files.
    for key in modules_info:
        Hw64 = torch.load(out_dir / f"{key}__H_w_tr64.pt", weights_only=True)
        Ha64 = torch.load(out_dir / f"{key}__H_a_tr64.pt", weights_only=True)
        torch.save(0.5 * (Hw64 + Ha64), out_dir / f"{key}__H_train_mix.pt")
        del Hw64, Ha64

        Hws = torch.load(out_dir / f"{key}__H_sel_w16.pt", weights_only=True)
        Has = torch.load(out_dir / f"{key}__H_sel_a16.pt", weights_only=True)
        torch.save(0.5 * (Hws + Has), out_dir / f"{key}__H_sel.pt")
        del Hws, Has

        for old, new in {
            "w_tr128": "train_wiki",
            "a_tr128": "train_agent",
            "rep_w32": "report_wiki",
            "rep_a32": "report_agent",
        }.items():
            (out_dir / f"{key}__H_{old}.pt").rename(out_dir / f"{key}__H_{new}.pt")
        for tmp_name in ["w_tr64", "a_tr64", "sel_w16", "sel_a16"]:
            (out_dir / f"{key}__H_{tmp_name}.pt").unlink()

    manifest = {
        "model_path": args.model_path,
        "batch_size": args.batch_size,
        "total_seconds": time.time() - t0,
        "targets": modules_info,
        "train_seqs": {"wiki": 128, "agent": 128, "mix": 128},
        "report_seqs": {"wiki": 32, "agent": 32},
        "sel_seqs": {"wiki": 16, "agent": 16, "mix": 32},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("Saved manifest:", manifest_path, flush=True)


if __name__ == "__main__":
    main()
