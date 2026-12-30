import argparse
import os
import sys
from types import SimpleNamespace

import torch

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"
sys.path.insert(0, PPL_CODE)
os.chdir(PPL_CODE)

import qwen as qmod
import datautils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args_cli = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    qmod.DEV = torch.device("cuda:0")

    orig_get_qwen = qmod.get_qwen

    def fixed_get_qwen(path):
        m = orig_get_qwen(path)
        if getattr(m.config, "hidden_size", None) is None:
            m.config.hidden_size = m.config.text_config.hidden_size
        return m

    qmod.get_qwen = fixed_get_qwen
    model = fixed_get_qwen(args_cli.model)
    model.eval()

    _, testloader = datautils.get_loaders(
        "wikitext2", nsamples=8, seed=0, model=args_cli.model, seqlen=model.seqlen
    )
    print(f"Test input_ids shape: {tuple(testloader.input_ids.shape)}", flush=True)
    ev_args = SimpleNamespace(
        nearest=False,
        eval_samples=0,
        wbits=16,
        sym=False,
        groupsize=-1,
        skip_prefixes=(),
    )
    qmod.qwen_eval(model, testloader, qmod.DEV, no_quant=True, args=ev_args)


if __name__ == "__main__":
    main()
