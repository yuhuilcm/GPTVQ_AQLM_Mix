import json
import sys
from pathlib import Path

import torch

from mix_quant import ROOT, AQLM_ROOT
from mix_quant.refine import quad_rel_mse

CKPTS = {
    "aqlm3_scale4_beam1_agentcal": "/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit_scale4/quant_output/0.pth",
    "aqlm3_scale4_beam4_agentcal": "/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit_scale4/param_ab/beam4/quant_output/0.pth",
    "aqlm3_scale4_beam4_wikicalib": "/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit_wikicalib/quant_output/0.pth",
    "aqlm2_scale4_beam4_agentcal": "/data/yuhui/soft/AQLM/experiments/qwen3_8_2bit_scale4/quant_output/0.pth",
    "aqlm2_scale4_beam4_wikicalib": "/data/yuhui/soft/AQLM_LYH/experiments/qwen3_8_2bit_scale4_wikicalib/quant_output/0.pth",
}


def main():
    dev = "cuda:0"
    cache = ROOT / "cache" / "module_hessians"
    sys.path.insert(0, str(AQLM_ROOT))
    results = {}
    for tag, p in CKPTS.items():
        if not Path(p).exists():
            continue
        layer = torch.load(p, map_location="cpu", weights_only=False)
        results[tag] = {}
        with torch.no_grad():
            for li_name, mk in [("linear_attn.in_proj_qkv", "L0__linear_attn_in_proj_qkv"), ("mlp.down_proj", "L0__mlp_down_proj")]:
                m = dict(layer.named_modules())[li_name]
                qw = m.quantized_weight.to(dev)
                W_a = qw().detach().float()
                m.quantized_weight.to("cpu")
                W_ref = torch.load(cache / f"{mk}__W.pt", weights_only=True).to(dev)
                Hw = torch.load(cache / f"{mk}__H_report_wiki.pt", weights_only=True).to(dev)
                Ha = torch.load(cache / f"{mk}__H_report_agent.pt", weights_only=True).to(dev)
                rw = quad_rel_mse(W_a, W_ref, Hw)
                ra = quad_rel_mse(W_a, W_ref, Ha)
                results[tag][mk] = {"report_rel_mse_wiki": rw, "report_rel_mse_agent": ra}
                print(tag, mk, f"wiki={rw:.6e} agent={ra:.6e}", flush=True)
                del W_a, W_ref, Hw, Ha, qw
                torch.cuda.empty_cache()
        del layer
    out = ROOT / "results" / "aqlm_module_h_reference.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
