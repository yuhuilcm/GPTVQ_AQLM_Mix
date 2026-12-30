import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="v2 model dir for non-vq tensors and metadata files")
    ap.add_argument("--assign-json", required=True, help='{"default": dir, "overrides": [{"layers": [...], "sub": [...], "source": dir}]}')
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    tpl = Path(args.template)
    spec = json.loads(Path(args.assign_json).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(tpl / "vq_config.json") as f:
        cfg = json.load(f)
    mods = list(cfg["quantized_modules"].keys())

    handles = {}
    source_files = {spec["default"]}
    for ov in spec.get("overrides", []):
        source_files.add(ov["source"])
    for d in source_files:
        handles[d] = safe_open(str(Path(d) / "model.safetensors"), framework="pt").__enter__()

    def src_for(full_name):
        parts = full_name.split(".")
        li = int(parts[3])
        short = ".".join(parts[4:])
        d = spec["default"]
        for ov in spec.get("overrides", []):
            layers = ov.get("layers", list(range(64)))
            subs = ov.get("sub")
            if li in layers and (not subs or any(s in short for s in subs)):
                d = ov["source"]
        return d

    # Inspect all keys in template handle to know exact vq tensor suffixes
    with safe_open(str(tpl / "model.safetensors"), framework="pt") as sf:
        all_tpl_keys = list(sf.keys())
        vq_suffixes = set()
        sample_name = mods[0]
        for k in all_tpl_keys:
            if k.startswith(sample_name + "."):
                vq_suffixes.add(k[len(sample_name):])
        vq_suffixes = sorted(vq_suffixes)
        print(f"vq tensor suffixes per module: {vq_suffixes}", flush=True)

        out = {}
        for k in all_tpl_keys:
            is_vq_of_mod = None
            for mn in mods:
                if k.startswith(mn + ".vq_"):
                    is_vq_of_mod = mn
                    break
            if is_vq_of_mod is None:
                out[k] = sf.get_tensor(k)

    print("Copying vq tensors per module from assigned sources ...", flush=True)
    by_source = {}
    for mn in mods:
        by_source.setdefault(src_for(mn), []).append(mn)
    for src, mlist in by_source.items():
        h = handles[src]
        for mn in mlist:
            for suf in vq_suffixes:
                out[mn + suf] = h.get_tensor(mn + suf)
        print(f"  {src}: {len(mlist)} modules", flush=True)

    assert len(out) == len(all_tpl_keys), (len(out), len(all_tpl_keys))
    save_file(out, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    print("Saved hybrid model.safetensors", flush=True)
    del out

    for f in tpl.iterdir():
        if f.name == "model.safetensors":
            continue
        if f.is_file():
            shutil.copy2(f, out_dir / f.name)
    print(f"Hybrid v2 model ready at {out_dir}", flush=True)


if __name__ == "__main__":
    main()
