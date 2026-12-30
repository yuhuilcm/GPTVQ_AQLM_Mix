from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    print("=== manifest ===")
    m = ROOT / "cache" / "module_hessians" / "manifest.json"
    print("module Hessian manifest:", m.exists())
    p = ROOT / "logs" / "pipeline_module_layer0.log"
    if p.exists():
        print("=== pipeline log ===")
        print(p.read_text()[-3000:])
    md = ROOT / "results" / "module_ablation"
    files = list(md.glob("*.json")) if md.exists() else []
    print(f"module ablation json results: {len(files)}")
    l0 = ROOT / "results" / "layer0_validation"
    if l0.exists():
        s = list(l0.rglob("summary.json"))
        print(f"layer0 completed summaries: {len(s)} -> {[x.parent.name for x in s]}")
    b = ROOT / "results" / "layer_blocks"
    if b.exists():
        s = list(b.rglob("summary.json"))
        print(f"block summaries: {len(s)} -> {[x.parent.name for x in s]}")


if __name__ == "__main__":
    main()
