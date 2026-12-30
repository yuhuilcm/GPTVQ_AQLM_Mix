import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPTVQ_CODE = ROOT / "gptvq_quant" / "gptvq"
AQLM_ROOT = ROOT / "AQLM"

import transformers

if not hasattr(transformers, "Conv1D"):
    class Conv1D:
        pass

    transformers.Conv1D = Conv1D

if str(GPTVQ_CODE) not in sys.path:
    sys.path.insert(0, str(GPTVQ_CODE))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
