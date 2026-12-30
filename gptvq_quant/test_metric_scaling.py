# Verify the gptvq_b patch: rdiag2 importance aligned with VQ scaling (alpha * E[s^2]).
#  1) parity: gptvq_b with --vq-scaling-blocksize -1 reproduces gptvq bit-exactly.
#  2) alignment: with scaling=64, weights handed to k-means (train) and to
#     vq_quantize (assign) equal alpha_j * mean_rows(s[:, j]^2) in scaled coords.
import importlib
import os
import sys

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))


def fresh_import(dirpath):
    for m in ("gptq", "vq_quant", "uniform_quantizers", "quant", "modelutils"):
        sys.modules.pop(m, None)
    ap = os.path.abspath(dirpath)
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != ap]
    sys.path.insert(0, ap)
    gptq = importlib.import_module("gptq")
    vq_quant = importlib.import_module("vq_quant")
    return gptq, vq_quant


def make_quantizer(vq_quant, scaling):
    return vq_quant.VQQuantizer(
        vq_dim=2,
        columns_per_group=256,
        vq_scaling_blocksize=scaling,
        vq_scaling_norm="max",
        vq_scaling_n_bits=4,
        vq_scaling_domain="log",
        kmeans_init_method="mahalanobis",
        assignment_chunk_size=None,
        kmeans_iters=5,
        codebook_bitwidth=8,
        quantize_per_codebook=True,
    )


def run_one(dirpath, scaling):
    gptq, vq_quant = fresh_import(dirpath)
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    out_f, in_f = 256, 512
    lin = torch.nn.Linear(in_f, out_f, bias=False).cuda()
    lin.weight.data = lin.weight.data.float()
    g = gptq.GPTQ(lin)
    X = torch.randn(4096, in_f).cuda()
    g.add_batch(X, (X @ lin.weight.data.t()).float())

    quantizer = make_quantizer(vq_quant, scaling)
    quantizer.configure(2)
    g.quantizer = quantizer

    alphas = []
    orig_hw = gptq.hessian_only_weights
    def hw(r_diag, eps=1e-12):
        a = orig_hw(r_diag, eps=eps)
        alphas.append(a.detach().float().cpu().clone())
        return a
    gptq.hessian_only_weights = hw

    captured = {"train": [], "assign": []}
    orig_fp = vq_quant.VQQuantizer.find_params
    def fp(self, Xq, weight=True, H_inv_diag=None):
        captured["train"].append(
            None if H_inv_diag is None else H_inv_diag.detach().float().cpu().clone()
        )
        return orig_fp(self, Xq, weight=weight, H_inv_diag=H_inv_diag)
    vq_quant.VQQuantizer.find_params = fp
    orig_vq = vq_quant.vq_quantize
    def vq(Xq, quantizer_, H_inv_diag=None, centroids=None):
        captured["assign"].append(
            None if H_inv_diag is None else H_inv_diag.detach().float().cpu().clone()
        )
        return orig_vq(Xq, quantizer_, H_inv_diag=H_inv_diag, centroids=centroids)
    vq_quant.vq_quantize = vq
    gptq.vq_quantize = vq

    W0 = lin.weight.data.clone()
    g.fasterquant(
        percdamp=0.01,
        groupsize=4096,
        include_m_step=True,
        use_vq=True,
        hessian_weighted_lookups=True,
        vq_train_metric="rdiag2",
        vq_assign_metric="rdiag2",
    )
    return W0, lin.weight.data.clone(), captured, alphas, vq_quant


print("== parity check: scaling=-1 ==")
W0a, W1a, _, _, _ = run_one(os.path.join(ROOT, "gptvq"), -1)
W0b, W1b, _, _, _ = run_one(os.path.join(ROOT, "gptvq_b"), -1)
assert torch.equal(W0a, W0b)
assert torch.equal(W1a, W1b), f"max diff {(W1a - W1b).abs().max()}"
print("PASS: gptvq_b reproduces gptvq bit-exactly with scaling disabled")

print("== alignment check: scaling=64 ==")
W0c, W1c, captured, alphas, vq_quant = run_one(os.path.join(ROOT, "gptvq_b"), 64)
alpha = alphas[0]
assert alpha.shape[0] == 512, alpha.shape

q = make_quantizer(vq_quant, 64)

# get_groupsize maps groupsize=4096 -> columns_per_group=256: the k-means
# group is 16 rows x 256 cols, so find_params is called once per 256 columns.
assert len(captured["train"]) == 2, len(captured["train"])

# Group 0 is quantized from the uncompensated weight: verify exactly.
w_train0 = captured["train"][0]
assert w_train0.shape[0] == 256, w_train0.shape
_, S_g0 = q.blockwise_normalize_data(W0c[:, :256].clone(), 64, "max", 4, "log")
s2_g0 = S_g0.float().pow(2).mean(dim=0).cpu()
exp_train0 = alpha[:256] * s2_g0
err = (w_train0 - exp_train0).abs().max() / exp_train0.abs().max()
assert err < 1e-4, f"train weight mismatch: rel err {err}"
print(f"PASS: train weights = alpha * E[s^2] (group 0, rel err {err:.2e})")

# Assign: first two calls cover column pairs (0,1) and (2,3) of block 0.
_, S_blk = q.blockwise_normalize_data(W0c[:, :128].clone(), 64, "max", 4, "log")
s2_blk = S_blk.float().pow(2).mean(dim=0).cpu()  # [128]
for k in range(2):
    w_a = captured["assign"][k]
    assert w_a.numel() == 2, w_a.shape
    exp_a = alpha[2 * k : 2 * k + 2] * s2_blk[2 * k : 2 * k + 2]
    err = (w_a.reshape(-1) - exp_a).abs().max() / exp_a.abs().max()
    assert err < 1e-4, f"assign weight {k} mismatch: rel err {err}"
print("PASS: assign weights = alpha * E[s^2] (first 2 pairs)")

# sanity: quantized weight actually reconstructs via (centroids*scale) and error is finite
assert torch.isfinite(W1c).all()
rel = ((W1c - W0c).norm() / W0c.norm()).item()
print(f"PASS: reconstruction finite, rel weight err {rel:.4f}")
print("ALL TESTS PASSED")
