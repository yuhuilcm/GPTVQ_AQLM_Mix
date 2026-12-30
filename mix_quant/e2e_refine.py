import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .packed import PackedVQWeight


@torch.no_grad()
def quantize_cb_int8_tensor(C: torch.Tensor) -> torch.Tensor:
    orig_shape = C.shape
    flat = C.reshape(-1, orig_shape[-2] * orig_shape[-1])
    qmin = flat.min(dim=1)[0].abs()
    qmax = flat.max(dim=1)[0]
    qmax = torch.max(qmin, qmax).unsqueeze(1).clamp_min(1e-30)
    scale = qmax / 127.0
    q = torch.clamp(torch.round(flat / scale), -128, 127) * scale
    return q.reshape(orig_shape)


@torch.no_grad()
def quantize_cb_int8_inplace_(C: torch.Tensor) -> None:
    C.copy_(quantize_cb_int8_tensor(C))


class _VQLinearCE(torch.autograd.Function):
    @staticmethod
    def _flat_idx(idx_u8, j_off, g_off, K, device):
        idx_u8_dev = idx_u8.to(device=device, non_blocking=True)
        return ((j_off[None, :] + g_off[:, None]) * K + idx_u8_dev.long()).reshape(-1)

    @staticmethod
    def forward(ctx, x, C, log_s, idx_u8, j_off, g_off, K, bs, ste_c):
        D = C.shape[-1]
        R, bs_count = log_s.shape
        C_eff = C if not ste_c else (C + (quantize_cb_int8_tensor(C) - C).detach())
        flat_idx = _VQLinearCE._flat_idx(idx_u8, j_off, g_off, K, x.device)
        s = log_s.exp().half().float()
        vals = torch.index_select(C_eff.reshape(-1, D), 0, flat_idx)
        W = (vals.reshape(R, bs_count, bs // D, D) * s[:, :, None, None]).reshape(R, -1).to(torch.bfloat16)
        out = F.linear(x, W, None)

        ctx.save_for_backward(C_eff, log_s, x)
        ctx.idx_u8_cpu = idx_u8
        ctx.j_off, ctx.g_off, ctx.K = j_off, g_off, K
        ctx.bs, ctx.R, ctx.bs_count, ctx.D = bs, R, bs_count, D
        return out

    @staticmethod
    def backward(ctx, dy):
        C, log_s, x = ctx.saved_tensors
        bs, R, bs_count, D = ctx.bs, ctx.R, ctx.bs_count, ctx.D
        flat_idx = _VQLinearCE._flat_idx(ctx.idx_u8_cpu, ctx.j_off, ctx.g_off, ctx.K, dy.device)
        s = log_s.exp().half().float()

        N = dy.numel() // R
        dy2 = dy.reshape(N, R).contiguous()
        x2 = x.reshape(N, -1).contiguous()

        vals = torch.index_select(C.reshape(-1, D), 0, flat_idx)
        Wf = (vals.reshape(R, bs_count, bs // D, D) * s[:, :, None, None]).reshape(R, -1)
        dx = (dy2 @ Wf.to(torch.bfloat16)).reshape_as(x)
        del vals

        try:
            dW = torch.matmul(dy2.t(), x2, out_dtype=torch.float32)
        except TypeError:
            dW = (dy2.t().float() @ x2.float())
        dW_c = dW.reshape(R, bs_count, bs // D, D)
        dC_val = (dW_c * s[:, :, None, None]).reshape(-1, D)
        dlog_s = (dW * Wf).reshape(R, bs_count, bs).sum(-1)
        del Wf, dW

        Cg = torch.zeros((C.numel() // D, D), device=C.device, dtype=torch.float32)
        Cg.index_add_(0, flat_idx, dC_val)
        dC = Cg.reshape_as(C)
        return dx, dC, dlog_s, None, None, None, None, None, None


class E2EVQLinear(nn.Module):
    def __init__(self, packed: PackedVQWeight, device, max_log_s_delta: float = 0.5, ste_c: bool = False):
        super().__init__()
        R, Cw, D, bs = packed.out_features, packed.in_features, packed.vq_dim, packed.scale_blocksize
        J, G, K, _ = packed.codebooks.shape
        rpg, cpg = packed.rows_per_group, packed.columns_per_group
        P = cpg // D
        self.out_features, self.in_features = R, Cw
        self.J, self.G, self.K, self.D = J, G, K, D
        self.rpg, self.cpg, self.bs, self.P, self.Kv = rpg, cpg, bs, P, K
        self.max_log_s_delta = max_log_s_delta
        self.ste_c = ste_c

        C_init = packed.codebooks.to(device=device, dtype=torch.float32).clone()
        quantize_cb_int8_inplace_(C_init)
        s_init = packed.scales.to(device=device, dtype=torch.float32).half().float()
        self.C_param = nn.Parameter(C_init)
        self.log_s = nn.Parameter(s_init.clamp_min(1e-30).log())
        self.register_buffer("log_s_init", self.log_s.detach().clone(), persistent=False)

        self.indices_u8_cpu = packed.indices.detach().cpu().to(torch.uint8).contiguous().pin_memory()
        j_off = (torch.arange(Cw // D, device=device) // P) * G
        g_off = (torch.arange(R, device=device) // rpg)
        self.register_buffer("j_off", j_off, persistent=False)
        self.register_buffer("g_off", g_off, persistent=False)

    def forward(self, x):
        return _VQLinearCE.apply(
            x, self.C_param, self.log_s, self.indices_u8_cpu,
            self.j_off, self.g_off, self.Kv, self.bs, self.ste_c,
        )

    @torch.no_grad()
    def post_step_project(self):
        self.log_s.clamp_(self.log_s_init - self.max_log_s_delta, self.log_s_init + self.max_log_s_delta)
        if not self.ste_c:
            quantize_cb_int8_inplace_(self.C_param)

    def to_packed(self) -> PackedVQWeight:
        with torch.no_grad():
            cbs = self.C_param.detach().to("cpu", dtype=torch.float32).clone()
            quantize_cb_int8_inplace_(cbs)
            s = self.log_s.detach().exp().half().float().cpu()
        return PackedVQWeight(cbs, self.indices_u8_cpu.cpu().clone(), s, self.rpg, self.cpg, self.bs, self.D)


class _ChunkedLMHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_tokens):
        B, T, H = hidden.shape
        total = B * T
        loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, T, chunk_tokens):
                e = min(T, s + chunk_tokens)
                lg = F.linear(hidden[:, s:e, :], weight).float()
                loss += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), targets[:, s:e].reshape(-1), reduction="sum")
        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_tokens = chunk_tokens
        ctx.total = total
        return loss / total

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, targets = ctx.saved_tensors
        B, T, H = hidden.shape
        ct = ctx.chunk_tokens
        dh = torch.empty_like(hidden)
        with torch.no_grad():
            for s in range(0, T, ct):
                e = min(T, s + ct)
                lg = F.linear(hidden[:, s:e, :], weight).reshape(-1, weight.shape[0]).float()
                prob = F.softmax(lg, dim=-1)
                tgt = targets[:, s:e].reshape(-1)
                prob.scatter_(1, tgt[:, None], prob.gather(1, tgt[:, None]) - 1.0)
                dlogits = (prob * (grad_out.float() / ctx.total)).to(weight.dtype)
                dh[:, s:e, :] = torch.matmul(dlogits, weight).reshape_as(dh[:, s:e, :])
        return dh, None, None, None


def lm_head_ce_loss(hidden, lm_head_module, input_ids, chunk_tokens=128):
    logits_input = hidden[:, :-1, :].contiguous()
    targets = input_ids[:, 1:].contiguous()
    return _ChunkedLMHeadCE.apply(logits_input, lm_head_module.weight, targets, chunk_tokens)


def enable_layer_checkpointing(text):
    for layer in text.layers:
        orig_forward = layer.forward
        def make_fwd(fn):
            def wrapped(*args, **kwargs):
                if not torch.is_grad_enabled():
                    return fn(*args, **kwargs)
                return checkpoint(fn, *args, use_reentrant=False, **kwargs)
            return wrapped
        layer.forward = make_fwd(orig_forward)


class WarmupCosineLR:
    def __init__(self, param_groups, total_steps, warmup_steps=5, min_ratio=0.05):
        self.param_groups = param_groups
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(0, warmup_steps)
        self.min_ratio = min_ratio
        self.base_lrs = [g["lr"] for g in param_groups]

    def step(self, step_idx):
        if self.warmup_steps > 0 and step_idx <= self.warmup_steps:
            factor = step_idx / self.warmup_steps
        else:
            t = (step_idx - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            t = min(1.0, max(0.0, t))
            factor = self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))
        for g, blr in zip(self.param_groups, self.base_lrs):
            g["lr"] = blr * factor


def attach_e2e_to_model(model, packed_all_layers: dict, device, max_log_s_delta: float = 0.5, ste_c: bool = False):
    from modelutils import find_layers
    from scripts.run_full_quantization import get_text

    text = get_text(model)
    device = torch.device(device)
    e2e_map = {}
    originals = {}
    for li, packed_map in packed_all_layers.items():
        layer = text.layers[li].to(device)
        full = find_layers(layer)
        for short, packed in packed_map.items():
            orig = full[short]
            e = E2EVQLinear(packed, device=device, max_log_s_delta=max_log_s_delta, ste_c=ste_c)
            parts = short.split(".")
            parent = layer
            for p in parts[:-1]:
                parent = getattr(parent, p)
            orig_cpu = orig.to("cpu")
            setattr(parent, parts[-1], e)
            originals[(li, short)] = (parent, parts[-1], orig_cpu)
            e2e_map[(li, short)] = e
    return text, e2e_map, originals


def detach_e2e_from_model(text, originals):
    for (_li, _short), (parent, attr, orig) in originals.items():
        setattr(parent, attr, orig)
    for layer in text.layers:
        layer.to("cpu")
