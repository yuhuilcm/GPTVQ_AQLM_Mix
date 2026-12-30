import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mix_quant.e2e_refine import attach_e2e_to_model, enable_layer_checkpointing, lm_head_ce_loss
from mix_quant.block_refine import load_packed_for_layer
from scripts.run_full_quantization import get_text

MODEL = "/data/models/Qwen3.8-27B"
SHARDS = str(ROOT / "paired_runs/b0_gptvq_w3_s4_wiki128/v1_shards")


def main():
    dev = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if getattr(model.config, "hidden_size", None) is None:
        model.config.hidden_size = model.config.text_config.hidden_size
    text = get_text(model)
    text.config.use_cache = False

    packed_all = {li: load_packed_for_layer(SHARDS, li) for li in range(64)}
    _, e2e_map, _ = attach_e2e_to_model(model, packed_all, dev)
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
    enable_layer_checkpointing(text)
    torch.cuda.empty_cache()
    print(f"Attached {len(e2e_map)} E2E linears; GPU mem {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    sys.path.insert(0, str(ROOT / "gptvq_quant/gptvq"))
    from datautils import get_loaders
    trainloader, testloader = get_loaders("wikitext2", nsamples=64, seed=0, model=MODEL, seqlen=2048)
    train_ids = torch.cat([b[0] for b in trainloader], dim=0)
    test_ids = testloader.input_ids

    @torch.no_grad()
    def eval_nll(n_win=8):
        nlls = []
        for i in range(n_win):
            ids = test_ids[:, i * 2048 : (i + 1) * 2048].to(dev)
            hidden = text(input_ids=ids, use_cache=False).last_hidden_state
            loss = lm_head_ce_loss(hidden, lm_head, ids)
            nlls.append(loss.item())
        return math.exp(sum(nlls) / len(nlls))

    ppl0 = eval_nll(8)
    print(f"Init model PPL on first 8 test windows: {ppl0:.4f}, peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)

    params = [
        {"params": [e.C_param for e in e2e_map.values()], "lr": 2e-4},
        {"params": [e.log_s for e in e2e_map.values()], "lr": 5e-4},
    ]
    opt = torch.optim.AdamW(params, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, fused=True)

    torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        t2 = time.time()
        loss_sum = 0.0
        for micro in range(2):
            ids = train_ids[(step * 2 + micro) % len(train_ids)][None, :].to(dev)
            hidden = text(input_ids=ids, use_cache=False).last_hidden_state
            loss = lm_head_ce_loss(hidden, lm_head, ids)
            loss.backward()
            loss_sum += loss.item()
        t_bwd = time.time() - t2
        t3 = time.time()
        gn = torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
        opt.step()
        for e in e2e_map.values():
            e.post_step_project()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t_step = time.time() - t3
        print(f"step {step}: train_loss={loss_sum:.4f}, fwd+bwd(2 micro)={t_bwd:.2f}s, opt+proj={t_step:.2f}s, peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB, gnorm={gn:.3f}", flush=True)

    ppl1 = eval_nll(8)
    print(f"After 3 steps PPL on first 8 test windows: {ppl1:.4f}", flush=True)


if __name__ == "__main__":
    main()
