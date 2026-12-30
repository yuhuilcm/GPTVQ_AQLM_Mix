import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_quant import ROOT


def main():
    d = ROOT / "results" / "module_ablation"
    rows = []
    for p in sorted(d.glob("*.json")):
        if p.name.endswith(".tmp") or p.name.startswith("summary"):
            continue
        rows.append(json.loads(p.read_text()))

    modules = sorted(set(r["module"] for r in rows))
    variants = ["base_s4", "base_s16", "s4_refine", "s16_refine", "s16_refine_s_only", "s16_refine_c_only", "s16_refine_reassign", "sb32_s16", "sb32_s16_refine", "w2_base_s4", "w2_base_s16", "w2_s4_refine", "w2_s16_refine"]
    lines = ["# 模块级消融汇总", ""]
    table_data = {}
    for mk in modules:
        lines += [f"## {mk}", "", "| 校准域 | 变体 | Linear磁盘bit/w | wiki报告NMSE | 相对base_s4变化 | agent报告NMSE | 相对base_s4变化 | 耗时(s) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        by_ck = {(r["calibration"], r["recipe"]["name"]): r for r in rows if r["module"] == mk}
        for cal in ["wiki", "agent", "mix"]:
            base = by_ck.get((cal, "base_s4"))
            for v in variants:
                r = by_ck.get((cal, v))
                if r is None:
                    continue
                w = r["metrics"]["report_rel_mse_wiki"]
                a = r["metrics"]["report_rel_mse_agent"]
                rc = r["recipe"]
                R, C = r["shape"]
                D = rc["vq_dim"]
                K = 2 ** int(round(rc["wbits"] * D))
                G = R // (rc["groupsize"] // rc["columns_per_group"])
                J = C // rc["columns_per_group"]
                cb_bits = (J * G * K * D + J * G * 4) * 8
                scale_bits = R * (C // rc["scale_blocksize"]) * 16
                disk_bits = ((R * (C // D)) * int(round(rc["wbits"] * D)) + cb_bits + scale_bits) / (R * C)
                if base:
                    dw = (w / base["metrics"]["report_rel_mse_wiki"] - 1) * 100
                    da = (a / base["metrics"]["report_rel_mse_agent"] - 1) * 100
                    dw_s = f"{dw:+.2f}%"
                    da_s = f"{da:+.2f}%"
                else:
                    dw_s = da_s = "—"
                t = r["wall_seconds"]
                lines.append(f"| {cal} | {v} | {disk_bits:.3f} | {w:.5e} | {dw_s} | {a:.5e} | {da_s} | {t:.1f} |")
        lines.append("")
        table_data[mk] = [r for r in rows if r["module"] == mk]
    out_md = ROOT / "results" / "module_ablation_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(out_md.read_text())


if __name__ == "__main__":
    main()
