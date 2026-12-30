# Validate the rdiag2 export path end-to-end on small linears with the exact
# full-run recipe. The full rdiag2 run restarted the M-step on ~every module,
# which used to leave quantizer.all_centroids stale; the export must match the
# fake-quant weight regardless of restarts.
import sys

import torch

sys.path.insert(0, "/data/heyingcai/gptvq-quant/gptvq")
from gptq import GPTQ
from vq_quant import VQQuantizer
from qwen import _export_module_tensors


class A:
    vq_dim = 2
    vq_scaling_blocksize = -1
    vq_scaling_norm = "max"
    vq_scaling_n_bits = 4
    vq_scaling_domain = "log"
    kmeans_init_method = "mahalanobis"
    assignment_chunk_size = 8192
    kmeans_iters = 100
    codebook_bitwidth = 8
    quantize_per_codebook = True
    quantize_during_kmeans = False
    kpp_n_subsample = 10000
    wbits = 2
    groupsize = 4096
    sym = False


args = A()
dev = torch.device("cuda:0")
torch.manual_seed(0)
ok = True
for shape in [(1024, 512), (96, 512), (48, 5120)]:
    rows, cols = shape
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
        include_m_step=True,
        use_vq=True,
        svd_rank=None,
        hessian_weighted_lookups=True,
        only_init_kmeans=False,
        vq_train_metric="rdiag2",
        vq_assign_metric="rdiag2",
        vq_metric_eps=1e-12,
    )
    W_fake = lin.weight.data.float().cpu()
    tensors, meta = _export_module_tensors(0, "test", g, lin.weight.data, args)
    key = "model.language_model.layers.0.test"
    cb = tensors[key + ".vq_codebook"].float()
    idxp = tensors[key + ".vq_indices"]
    J, G, K, D = cb.shape
    P = cols // D
    cpg, rpg = meta["columns_per_group"], meta["rows_per_group"]
    i0 = (idxp & 0xF).long()
    i1 = (idxp >> 4).long()
    I = torch.stack([i0, i1], dim=2).reshape(rows, P)
    jj = torch.arange(P) // (cpg // D)
    gg = torch.arange(rows) // rpg
    W_hat = cb[jj.expand(rows, -1), gg[:, None].expand(-1, P), I].reshape(rows, cols).float()
    rel = (W_hat - W_fake).abs().max().item() / W_fake.abs().max().item()
    passed = rel < 5e-3
    ok &= passed
    print(f"shape={shape} meta.bs={meta['scale_blocksize']} max rel err = {rel:.2e}",
          "OK" if passed else "FAIL")

print("RDIMG2_EXPORT_" + ("PASS" if ok else "FAIL"))
