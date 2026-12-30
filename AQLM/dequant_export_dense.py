"""packed 量化模型 (AQLM scale4 vLLM 布局 / GPTQ / int8 embed) → 稠密 bf16 导出.

用于 heyingcai ppl 评测包对齐 (只接受稠密 bf16 目录):
  /data/miniforge3/envs/yuhui_aqlm/bin/python dequant_export_dense.py \
      <packed模型目录> <输出目录> [--device cuda:0]

布局约定 (与 libs/merge_model.py ca030ce + export_qwen3_8_packed.py 一致):
  AQLM:   <mod>.codes [out, in_groups, nbooks] int8 (0..255 回绕)
          <mod>.codebooks [nbooks, 256, 1, 8] bf16
          <mod>.scales_clusters [out, 2**scale_nbits] bf16
          <mod>.scales_indices [out, in_groups//2] uint8 (两个 4bit nibble)
          W[o, i] = sum_c codebook[c, codes[o,g,c], 0, i%8] * scale[o, g]
  GPTQ:   <mod>.qweight/qzeros/scales/g_idx (GPTQModel 原生布局, 语义同
          gptqmodel.utils.model_dequant.convert_gptq_file)
  int8 embed: <mod>.weight_int8 [rows, cols] int8 + <mod>.weight_scale
          [rows, cols//group] bf16, W = int8 * scale 按组广播

输出: 稠密 bf16 safetensors (分片) + 去掉 quantization_config 的 config.json。
"""
import argparse
import json
import math
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

AQLM_SUFF = ("codes", "codebooks", "scales_clusters", "scales_indices")
GPTQ_SUFF = ("qweight", "qzeros", "scales", "g_idx")


def unpack_scale_indices(packed: torch.Tensor) -> torch.Tensor:
    assert packed.dtype == torch.uint8
    lo = (packed & 0xF).to(torch.int64)
    hi = (packed >> 4).to(torch.int64)
    return torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2)


def dequant_aqlm(codes, codebooks, clusters, indices) -> torch.Tensor:
    codes_u = codes.to(torch.int64) % (2 ** (codebooks.shape[1].bit_length() - 1))
    scales = clusters.gather(1, unpack_scale_indices(indices))[:, :, None, None]
    num_out_groups, num_in_groups, num_codebooks = codes_u.shape
    offsets = torch.arange(0, num_codebooks * codebooks.shape[1], codebooks.shape[1],
                           device=codes_u.device)
    flat = torch.nn.functional.embedding_bag(
        codes_u.flatten(0, -2) + offsets,
        codebooks.flatten(0, 1).flatten(-2, -1).to(torch.float32),
        mode="sum")
    gw = flat.view(num_out_groups, num_in_groups, *codebooks.shape[2:]).mul(
        scales.to(torch.float32))
    out_group_size, in_group_size = codebooks.shape[2], codebooks.shape[3]
    return (gw.swapaxes(-3, -2)
            .reshape(num_out_groups * out_group_size,
                     num_in_groups * in_group_size)
            .to(torch.bfloat16))


def dequant_gptq(qweight, qzeros, scales, g_idx, bits: int, planar: bool,
                 v1_qzeros: bool, device) -> torch.Tensor:
    from gptqmodel.utils.model_dequant import (
        _correct_gptq_v1_qzeros, unpack_cols, unpack_rows)
    qweight = qweight.to(device)
    qzeros = qzeros.to(device)
    if v1_qzeros and not planar:
        qzeros = _correct_gptq_v1_qzeros(qzeros, bits, planar=planar)
    weight_int = unpack_rows(qweight, bits, planar=planar).to(device)
    zeros = unpack_cols(qzeros, bits, planar=planar).to(device)
    g_idx = g_idx.to(device, torch.long)
    scales_full = scales.to(device, torch.float32)[g_idx]
    zeros_full = zeros.to(device, torch.float32)[g_idx]
    weight = (weight_int.to(torch.float32) - zeros_full) * scales_full
    return weight.to(torch.bfloat16).t().contiguous().cpu()


def dequant_int8(weight_int8, weight_scale) -> torch.Tensor:
    rows, cols = weight_int8.shape
    group = cols // weight_scale.shape[1]
    return (weight_int8.to(torch.float32)
            * weight_scale.to(torch.float32).repeat_interleave(group, dim=1)
            ).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-shard-gb", type=float, default=4.0)
    args = ap.parse_args()

    src, dst = args.model_dir.rstrip("/"), args.out_dir.rstrip("/")
    assert not os.path.exists(dst), f"{dst} 已存在"
    os.makedirs(dst)

    st_files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    key2file = {}
    for fn in st_files:
        with safe_open(os.path.join(src, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                key2file[k] = fn

    def class_of(k):
        for s in AQLM_SUFF:
            if k.endswith("." + s):
                return "aqlm", k[: -(len(s) + 1)]
        for s in GPTQ_SUFF:
            if k.endswith("." + s):
                return "gptq", k[: -(len(s) + 1)]
        if k.endswith(".weight_int8"):
            return "int8", k[: -len(".weight_int8")]
        return "plain", k

    groups = {}
    for k in key2file:
        kind, pre = class_of(k)
        if kind != "plain":
            groups.setdefault((kind, pre), set()).add(k)
    aqlm_n = sum(1 for g in groups if g[0] == "aqlm")
    gptq_n = sum(1 for g in groups if g[0] == "gptq")
    int8_n = sum(1 for g in groups if g[0] == "int8")

    # GPTQ 位宽/格式语义来自 config
    cfg = json.load(open(os.path.join(src, "config.json")))
    quant_cfg = cfg.get("quantization_config") or {}
    gptq_bits = quant_cfg.get("bits", 4)
    fmt = str(quant_cfg.get("checkpoint_format") or quant_cfg.get("format") or "").lower()
    from gptqmodel.utils.model_dequant import PLANAR_BITS, _uses_gptq_v1_qzeros
    gptq_planar = fmt == "gptq_p" or gptq_bits in PLANAR_BITS
    gptq_v1z = _uses_gptq_v1_qzeros(quant_cfg)
    if gptq_n:
        print(f"GPTQ 语义: bits={gptq_bits} planar={gptq_planar} v1_qzeros={gptq_v1z}")

    meta = {}
    meta_path = os.path.join(src, "int8_embed_meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    embed_group = meta.get("group_size", 128)

    dev = args.device if torch.cuda.is_available() else "cpu"
    done_groups = set()
    shard_idx, shard = 0, {}
    shard_bytes = 0
    max_bytes = int(args.max_shard_gb * (1 << 30))
    weight_map = {}

    def flush():
        nonlocal shard_idx, shard, shard_bytes
        if not shard:
            return
        fn = f"model-{shard_idx:05d}-of-xxxx.safetensors"
        nbytes = sum(v.numel() * v.element_size() for v in shard.values())
        save_file(shard, os.path.join(dst, fn), metadata={"format": "pt"})
        for k in shard:
            weight_map[k] = fn
        print(f"写出 {fn}: {len(shard)} tensors, {nbytes/1e9:.2f} GB", flush=True)
        shard_idx += 1
        shard, shard_bytes = {}, 0

    def put(k, v):
        nonlocal shard_bytes
        if shard and shard_bytes + v.numel() * v.element_size() > max_bytes:
            flush()
        shard[k] = v
        shard_bytes += v.numel() * v.element_size()

    for fn in st_files:
        with safe_open(os.path.join(src, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                kind, pre = class_of(k)
                if kind == "plain":
                    put(k, f.get_tensor(k))
                    continue
                gid = (kind, pre)
                if gid in done_groups:
                    continue
                need = {s: f"{pre}.{s}" for s in
                        (AQLM_SUFF if kind == "aqlm"
                         else GPTQ_SUFF if kind == "gptq"
                         else ("weight_int8", "weight_scale"))}
                missing = [s for s, kk in need.items() if kk not in key2file]
                assert not missing, f"{pre} 缺少 {missing}"
                ts = {s: (f.get_tensor(need[s]) if key2file[need[s]] == fn
                          else safe_open(os.path.join(src, key2file[need[s]]),
                                         framework="pt", device="cpu").get_tensor(need[s]))
                      for s in need}
                if kind == "aqlm":
                    w = dequant_aqlm(ts["codes"].to(dev), ts["codebooks"].to(dev),
                                     ts["scales_clusters"].to(dev),
                                     ts["scales_indices"].to(dev)).cpu()
                elif kind == "gptq":
                    w = dequant_gptq(ts["qweight"], ts["qzeros"], ts["scales"],
                                     ts["g_idx"], gptq_bits, gptq_planar,
                                     gptq_v1z, dev)
                else:
                    assert ts["weight_scale"].shape[1] * embed_group == ts["weight_int8"].shape[1]
                    w = dequant_int8(ts["weight_int8"], ts["weight_scale"])
                put(f"{pre}.weight", w)
                done_groups.add(gid)
                if len(done_groups) % 50 == 0:
                    print(f"dequant {len(done_groups)}/{aqlm_n+gptq_n+int8_n}", flush=True)
    flush()

    n_shards = shard_idx
    for k, fn in list(weight_map.items()):
        weight_map[k] = fn.replace("of-xxxx", f"of-{n_shards:05d}")
    for k, fn in list(weight_map.items()):
        old = os.path.join(dst, fn.replace(f"of-{n_shards:05d}", "of-xxxx"))
        new = os.path.join(dst, fn)
        if old != new and os.path.exists(old):
            os.replace(old, new)
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

    # 非权重文件: 全量拷贝, config.json 去掉量化配置
    for fn in os.listdir(src):
        if fn.endswith(".safetensors") or fn in (
                "model.safetensors.index.json", "int8_embed_meta.json"):
            continue
        sp = os.path.join(src, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst, fn))
    cfg.pop("quantization_config", None)
    cfg.pop("mixed_quantization_config", None)
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"完成: AQLM {aqlm_n} 组, GPTQ {gptq_n} 组, int8 {int8_n} 组, "
          f"{n_shards} 分片 -> {dst}")


if __name__ == "__main__":
    main()
