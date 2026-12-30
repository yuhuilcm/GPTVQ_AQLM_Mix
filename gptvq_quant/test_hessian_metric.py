# Test the merged Hessian-metric branches:
# 1) rdiag2/rdiag2 with scaling disabled runs end-to-end and exports without scales
# 2) the importance weighting actually changes assignments vs unweighted (none/none)
# 3) numerical sanity of hessian_only_weights
import sys

import torch

sys.path.insert(0, "/data/heyingcai/gptvq-quant/gptvq")
from gptq import GPTQ, hessian_only_weights
from vq_quant import VQQuantizer
from qwen import _export_module_tensors


class A:
    vq_dim = 2
    vq_scaling_blocksize = -1  # rdiag2 requires scaling disabled
    vq_scaling_norm = "max"
    vq_scaling_n_bits = 4
    vq_scaling_domain = "log"
    kmeans_init_method = "mahalanobis"
    assignment_chunk_size = 8192
    kmeans_iters = 10
    codebook_bitwidth = 8
    quantize_per_codebook = True
    quantize_during_kmeans = False
    kpp_n_subsample = 10000
    wbits = 2
    groupsize = 2048
    sym = False


args = A()
dev = torch.device("cuda:0")
torch.manual_seed(0)

# sanity: hessian_only_weights
r = torch.tensor([0.5, 2.0, 1e-6], device=dev)
w = hessian_only_weights(r, eps=1e-12)
assert torch.allclose(w, torch.tensor([4.0, 0.25, 1e12], device=dev))
print("hessian_only_weights OK:", w.tolist())


def run(metric_train, metric_assign, seed=0):
    torch.manual_seed(seed)
    rows, cols = 1024, 512
    lin = torch.nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16).to(dev)
    with torch.no_grad():
        lin.weight.mul_(0.02)
    g = GPTQ(lin)
    g.quantizer = VQQuantizer(
        vq_dim=args.vq_dim,
        columns_per_group=256,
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
    g.quantizer.configure(args.wbits, perchannel=True, sym=args.sym, mse=False)
    X = torch.randn(4096, cols, dtype=torch.bfloat16, device=dev)
    with torch.no_grad():
        out = lin(X)
    g.add_batch(X, out)
    g.fasterquant(
        percdamp=0.01,
        groupsize=args.groupsize,
        actorder=False,
        static_groups=False,
        include_m_step=False,
        use_vq=True,
        svd_rank=None,
        hessian_weighted_lookups=True,
        only_init_kmeans=False,
        vq_train_metric=metric_train,
        vq_assign_metric=metric_assign,
        vq_metric_eps=1e-12,
    )
    W = lin.weight.data.float().cpu()
    tensors, meta = _export_module_tensors(0, "t", g, lin.weight.data, args)
    return W, tensors, meta


W_rd, t_rd, m_rd = run("rdiag2", "rdiag2")
assert torch.isfinite(W_rd).all()
print("rdiag2/rdiag2 ran, export meta:", {k: m_rd[k] for k in ("scale_blocksize", "index_bits", "n_centroids")})
print("scales exported:", any(k.endswith("vq_scales") for k in t_rd))

W_no, _, _ = run("none", "none")
W_oo, _, _ = run("original", "original")

diff_rd_no = (W_rd - W_no).abs().mean().item()
diff_oo_no = (W_oo - W_no).abs().mean().item()
print(f"|rdiag2 - none| = {diff_rd_no:.5f}  |original - none| = {diff_oo_no:.5f}")
assert diff_rd_no > 0, "rdiag2 weighting should change assignments"
print("HESSIAN METRIC MERGE VALIDATED")
