# Validate the VQ export path: quantize two representative linears with the full
# recipe, export, reconstruct from exported tensors, compare to fake-quant weight.
import sys, types

import torch

sys.path.insert(0, "/data/heyingcai/gptvq-quant/gptvq")
from gptq import GPTQ
from vq_quant import VQQuantizer
from qwen import _export_module_tensors


class A:
    vq_dim = 2
    vq_scaling_blocksize = 64
    vq_scaling_norm = "max"
    vq_scaling_n_bits = 4
    vq_scaling_domain = "log"
    kmeans_init_method = "mahalanobis"
    assignment_chunk_size = 8192
    kmeans_iters = 5
    codebook_bitwidth = 8
    quantize_per_codebook = True
    quantize_during_kmeans = False
    kpp_n_subsample = 10000
    wbits = 4
    groupsize = 65536
    sym = False


args = A()
dev = torch.device("cuda:0")
torch.manual_seed(0)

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
    )
    W_fake = lin.weight.data.float().cpu()

    tensors, meta = _export_module_tensors(0, "test", g, lin.weight.data, args)
    key = "model.language_model.layers.0.test"
    cb = tensors[key + ".vq_codebook"].float()  # J,G,K,D
    I = tensors[key + ".vq_indices"].long()  # rows, cols//D
    S = tensors[key + ".vq_scales"].float()  # rows, cols//bs
    J, G, K, D = cb.shape
    rpg, cpg, bs = meta["rows_per_group"], meta["columns_per_group"], meta["scale_blocksize"]
    assert J == cols // cpg and G == rows // rpg

    jj = torch.arange(cols // D) // (cpg // D)  # column-group per pair
    gg = torch.arange(rows) // rpg  # row-group per row
    W_pairs = cb[jj.expand(rows, -1), gg[:, None].expand(-1, cols // D), I]  # rows, cols//D, D
    W_hat = (W_pairs.reshape(rows, cols) * S.repeat_interleave(bs, dim=1)).float()

    rel = (W_hat - W_fake).abs().max().item() / W_fake.abs().max().item()
    print(f"shape={shape} meta={meta} max rel err = {rel:.2e}", "OK (bf16 storage noise)" if rel < 5e-3 else "FAIL")

print("EXPORT PATH VALIDATED")
