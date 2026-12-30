import os, sys, torch
from types import SimpleNamespace
sys.path.insert(0, "/data/yuhui/soft/GPTVQ_AQLM_Mix/gptvq_quant/gptvq")
os.chdir("/data/yuhui/soft/GPTVQ_AQLM_Mix/gptvq_quant/gptvq")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
import qwen as qmod
import datautils
torch.backends.cuda.matmul.allow_tf32 = False
dev = torch.device("cuda:0")
qmod.DEV = dev
model = qmod.get_qwen("/data/models/Qwen3.8-27B").eval()
model.config.use_cache = False
if getattr(model.config, "hidden_size", None) is None:
    model.config.hidden_size = model.config.text_config.hidden_size
_, testloader = datautils.get_loaders("wikitext2", nsamples=8, seed=0, model="/data/models/Qwen3.8-27B", seqlen=2048)
ev_args = SimpleNamespace(nearest=False, eval_samples=0, wbits=16, sym=False, groupsize=-1, skip_prefixes=())
print("BF16 testenc tokens:", testloader.input_ids.shape, flush=True)
qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
# load B0 v1_full dense state dict into model
from safetensors.torch import load_file
sd = load_file("/data/yuhui/soft/GPTVQ_AQLM_Mix/eval_models/b0_work/v1_full/model.safetensors")
missing, unexpected = model.load_state_dict(sd, strict=False)
print("loaded B0 dense: missing", len(missing), "unexpected", len(unexpected), flush=True)
qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
