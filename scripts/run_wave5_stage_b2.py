import json
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")
PY = str(ROOT / ".venv/bin/python")
M09_DIR = "/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s"

COMP = {
    "M09": M09_DIR,
    "A": str(ROOT / "eval_models/V5A_n256_p03_gs16d10-v2"),
    "B": str(ROOT / "eval_models/V5B_n192_p025_gs20d10-v2"),
    "C": str(ROOT / "eval_models/V5C_n128_p03_gs16d02-v2"),
    "D": str(ROOT / "eval_models/V5D_n128_p02_gs16d10-v2"),
    "E": str(ROOT / "eval_models/V5E_n128_p03_gs16d10_ag15-v2"),
    "F": str(ROOT / "eval_models/V5F_n256_p025_gs16d10-v2") if (ROOT / "eval_models/V5F_n256_p025_gs16d10-v2").exists() else str(ROOT / "eval_models/V5F_n256_p025_bs64_gs16d10-v2"),
}

BASE_RUN = ROOT / "full_ptq_wave5"
LOG = BASE_RUN / "stage_b2.log"

ATTN = ["linear_attn", "self_attn"]
MLP = ["mlp."]
GU = ["mlp.gate_proj", "mlp.up_proj"]
DOWN = ["mlp.down_proj"]
AIN = ["linear_attn.in_proj_qkv", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
AOUT = ["linear_attn.out_proj", "self_attn.o_proj"]
ALL_L = list(range(64))
EX1631 = [i for i in range(64) if not (16 <= i <= 31)]
L16_31 = list(range(16, 32))


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def env_for(gpu, extra_path=None):
    e = os.environ.copy()
    e.update({
        "PYTHONPATH": extra_path or f"{ROOT}:{ROOT}/gptvq_quant/gptvq",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "16",
        "MKL_NUM_THREADS": "16",
    })
    return e


def ov(src, layers=ALL_L, sub=None):
    d = {"source": src, "layers": layers}
    if sub:
        d["sub"] = sub
    return d


def build_worker_jobs():
    w0 = []
    for x in ("A", "F"):
        w0 += [
            (f"{x}_all_48_63", {"base": "M09", "overrides": [ov(x, list(range(48, 64)))]}),
            (f"M09_{x}gu_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, GU)]}),
            (f"M09_{x}down_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, DOWN)]}),
            (f"M09_{x}ain_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, AIN)]}),
            (f"M09_{x}aout_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, AOUT)]}),
            (f"M09_{x}gu_all", {"base": "M09", "overrides": [ov(x, ALL_L, GU)]}),
        ]
    w0 += [
        ("A_ex1631_M09", {"base": "A", "overrides": [ov("M09", L16_31)]}),
        ("M09_Aattn_ex1631", {"base": "M09", "overrides": [ov("A", EX1631, ATTN)]}),
        ("M09_Amlp_ex1631", {"base": "M09", "overrides": [ov("A", EX1631, MLP)]}),
        ("M09_Amlp_all", {"base": "M09", "overrides": [ov("A", ALL_L, MLP)]}),
        ("Abase_M09mlp_ex1631", {"base": "A", "overrides": [ov("M09", EX1631, MLP)]}),
        ("FattnEx_FmlpEx", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("F", EX1631, MLP)]}),
        ("FattnEx_FguEx", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("F", EX1631, GU)]}),
        ("FattnEx_FdownEx", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("F", EX1631, DOWN)]}),
        ("FattnEx_AmlpEx", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("A", EX1631, MLP)]}),
        ("FattnEx_AguEx", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("A", EX1631, GU)]}),
        ("FattnEx_AdownEx", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("A", EX1631, DOWN)]}),
        ("M09_Fattn_all", {"base": "M09", "overrides": [ov("F", ALL_L, ATTN)]}),
        ("M09_Fattn_AguEx", {"base": "M09", "overrides": [ov("F", ALL_L, ATTN), ov("A", EX1631, GU)]}),
        ("FattnEx_Amlp48_63", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("A", list(range(48, 64)), MLP)]}),
        ("FattnEx_Fdown48_63", {"base": "M09", "overrides": [ov("F", EX1631, ATTN), ov("F", list(range(48, 64)), DOWN)]}),
    ]

    w1 = []
    for x in ("C", "D"):
        w1 += [
            (f"M09_{x}all_48_63", {"base": "M09", "overrides": [ov(x, list(range(48, 64)))]}),
            (f"M09_{x}gu_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, GU)]}),
            (f"M09_{x}down_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, DOWN)]}),
            (f"M09_{x}ain_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, AIN)]}),
            (f"M09_{x}aout_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, AOUT)]}),
            (f"M09_{x}gu_all", {"base": "M09", "overrides": [ov(x, ALL_L, GU)]}),
            (f"M09_{x}down_all", {"base": "M09", "overrides": [ov(x, ALL_L, DOWN)]}),
        ]
    w1 += [
        ("D32_47_C48_63", {"base": "M09", "overrides": [ov("D", list(range(32, 48))), ov("C", list(range(48, 64)))]}),
        ("C0_15_D32_47", {"base": "M09", "overrides": [ov("C", list(range(0, 16))), ov("D", list(range(32, 48)))]}),
        ("C0_15_D32_47_C48_63", {"base": "M09", "overrides": [ov("C", list(range(0, 16))), ov("D", list(range(32, 48))), ov("C", list(range(48, 64)))]}),
        ("D32_47_M09mlp_ex1631", {"base": "M09", "overrides": [ov("D", list(range(32, 48))), ov("C", EX1631, MLP)]}),
        ("Cdown_Dgu_ex1631", {"base": "M09", "overrides": [ov("C", EX1631, DOWN), ov("D", EX1631, GU)]}),
        ("Ddown_Cgu_ex1631", {"base": "M09", "overrides": [ov("D", EX1631, DOWN), ov("C", EX1631, GU)]}),
        ("Ddown_ex1631_Dattn_32_47", {"base": "M09", "overrides": [ov("D", EX1631, DOWN), ov("D", list(range(32, 48)), ATTN)]}),
        ("CattnEx_DdownEx", {"base": "M09", "overrides": [ov("C", EX1631, ATTN), ov("D", EX1631, DOWN)]}),
    ]

    w2 = []
    for x in ("B", "E"):
        w2 += [
            (f"M09_{x}all_48_63", {"base": "M09", "overrides": [ov(x, list(range(48, 64)))]}),
            (f"M09_{x}gu_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, GU)]}),
            (f"M09_{x}down_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, DOWN)]}),
            (f"M09_{x}ain_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, AIN)]}),
            (f"M09_{x}aout_ex1631", {"base": "M09", "overrides": [ov(x, EX1631, AOUT)]}),
            (f"M09_{x}gu_all", {"base": "M09", "overrides": [ov(x, ALL_L, GU)]}),
        ]
    w2 += [
        ("M09_Eattn_16_31", {"base": "M09", "overrides": [ov("E", L16_31, ATTN)]}),
        ("M09_Eattn_32_63", {"base": "M09", "overrides": [ov("E", list(range(32, 64)), ATTN)]}),
        ("M09_Eattn_all", {"base": "M09", "overrides": [ov("E", ALL_L, ATTN)]}),
        ("M09_Bdown_0_15", {"base": "M09", "overrides": [ov("B", list(range(0, 16)), DOWN)]}),
        ("M09_Bdown_48_63", {"base": "M09", "overrides": [ov("B", list(range(48, 64)), DOWN)]}),
        ("M09_Edown_0_15", {"base": "M09", "overrides": [ov("E", list(range(0, 16)), DOWN)]}),
        ("M09_Edown_48_63", {"base": "M09", "overrides": [ov("E", list(range(48, 64)), DOWN)]}),
        ("M09_EattnEx_BdownEx", {"base": "M09", "overrides": [ov("E", EX1631, ATTN), ov("B", EX1631, DOWN)]}),
        ("M09_Eattn_32_47", {"base": "M09", "overrides": [ov("E", list(range(32, 48)), ATTN)]}),
        ("M09_Emlp_48_63", {"base": "M09", "overrides": [ov("E", list(range(48, 64)), MLP)]}),
        ("M09_Bmlp_48_63", {"base": "M09", "overrides": [ov("B", list(range(48, 64)), MLP)]}),
        ("M09_Egu_48_63", {"base": "M09", "overrides": [ov("E", list(range(48, 64)), GU)]}),
    ]
    return [(0, ["M09", "A", "F"], w0), (1, ["M09", "C", "D"], w1), (2, ["M09", "B", "E"], w2)]


def run_worker(wid, src_keys, items, gpu):
    margs = ",".join(f"{k}={COMP[k]}" for k in src_keys)
    op = (ROOT / f"results/wave5_b2_ppl_w{wid}.json").resolve()
    jobs = [{"tag": f"w{wid}_{tag}", "base": j["base"], "overrides": j["overrides"]} for tag, j in items]
    # unique tags
    seen = {}
    for j in jobs:
        t = j["tag"]
        if t in seen:
            seen[t] += 1
            j["tag"] = f"{t}_{seen[t]}"
        else:
            seen[t] = 1

    for i in range(0, len(jobs), 4):
        chunk = jobs[i:i + 4]
        jp = (BASE_RUN / f"b2_w{wid}_chunk{i//4}.json").resolve()
        jp.write_text(json.dumps(chunk, indent=2))
        cmd = [
            PY, "scripts/eval_v2_hybrid_ppl.py", "--models", margs,
            "--jobs-json", str(jp), "--device", "cuda:0", "--out-json", str(op),
        ]
        for attempt in (1, 2):
            lg = ROOT / f"logs/wave5_b2_w{wid}_c{i//4}_a{attempt}.log"
            with open(lg, "wb") as lf:
                rc = subprocess.call(cmd, cwd=str(ROOT), env=env_for(gpu), stdout=lf, stderr=subprocess.STDOUT)
            done = json.loads(op.read_text()) if op.exists() else {}
            if rc == 0 and all(j["tag"] in done for j in chunk):
                break
            log(f"w{wid} chunk {i//4} attempt {attempt} rc={rc} incomplete, retrying remaining")
            time.sleep(5)
    log(f"Worker w{wid} finished")


def canonical_sig(job):
    # returns assignment tuple over sorted module keys using job's logical source tags
    vq = json.loads((Path(COMP["M09"]) / "vq_config.json").read_text())
    keys = sorted(
        (int(k.split(".")[3]), ".".join(k.split(".")[4:]))
        for k in vq["quantized_modules"]
    )
    out = []
    for li, short in keys:
        src = job["base"]
        for o in job.get("overrides", []):
            if li in o.get("layers", ALL_L):
                subs = o.get("sub")
                if not subs or any(s in short for s in subs):
                    src = o["source"]
        out.append(src)
    return tuple(out)


def to_spec(job):
    return {
        "default": COMP[job["base"]],
        "overrides": [
            {k: (COMP[v] if k == "source" else v) for k, v in o.items()}
            for o in job.get("overrides", [])
        ],
    }


def main():
    threads = []
    for wid, srcs, items in build_worker_jobs():
        t = threading.Thread(target=run_worker, args=(wid, srcs, items, wid))
        t.start()
        threads.append(t)
        time.sleep(5)
    for t in threads:
        t.join()

    # Merge old Stage B valid results and new B2 results
    pool = []  # list of (job, ppl)
    for s in "BCDEF":
        d = json.loads((ROOT / f"results/wave5_hyb_ppl_{s}.json").read_text())
        old_jobs = json.loads((BASE_RUN / f"hyb_jobs_{s}.json").read_text())
        for j in old_jobs:
            if j["tag"] in d:
                conv = {
                    "base": s if j["base"] == "X" else j["base"],
                    "overrides": [
                        {k: (s if (k == "source" and v == "X") else v) for k, v in o.items()}
                        for o in j.get("overrides", [])
                    ],
                }
                pool.append((conv, d[j["tag"]]))

    new_ppl = {}
    for wid in range(3):
        p = ROOT / f"results/wave5_b2_ppl_w{wid}.json"
        if p.exists():
            new_ppl.update(json.loads(p.read_text()))
    for wid, _, items in build_worker_jobs():
        jobs = [{"tag": f"w{wid}_{tag}", "base": j["base"], "overrides": j["overrides"]} for tag, j in items]
        seen = {}
        for idx, j in enumerate(jobs):
            t = j["tag"]
            if t in seen:
                seen[t] += 1
                jobs[idx]["tag"] = f"{t}_{seen[t]}"
            else:
                seen[t] = 1
        for j in jobs:
            if j["tag"] in new_ppl:
                pool.append(({"base": j["base"], "overrides": j["overrides"]}, new_ppl[j["tag"]]))

    by_sig = {}
    for job, ppl in pool:
        sig = canonical_sig(job)
        if sig not in by_sig or ppl < by_sig[sig][1]:
            by_sig[sig] = (job, ppl)
    uniq = sorted(by_sig.values(), key=lambda x: x[1])
    ranked_out = [{"rank": i + 1, "ppl": p, "job": j} for i, (j, p) in enumerate(uniq)]
    (BASE_RUN / "b2_ranked_unique.json").write_text(json.dumps(ranked_out, indent=2))
    log(f"Merged {len(pool)} runs into {len(uniq)} unique assignments. Top 10: {[(round(p,6), j['base'], len(j.get('overrides',[]))) for j,p in uniq[:10]]}")

    # Build top 4 distinct candidates
    m09_ppl = 7.171758651733398
    top = uniq[:4]
    sel = []
    for k, (job, ppl) in enumerate(top, 1):
        spec_p = (BASE_RUN / f"top{k}_assign.json").resolve()
        spec_p.write_text(json.dumps(to_spec(job), indent=2))
        out_dir = (ROOT / f"eval_models/HYB5_R{k}-v2").resolve()
        cmd = [PY, "scripts/build_hybrid_v2.py", "--template", M09_DIR,
               "--assign-json", str(spec_p), "--out-dir", str(out_dir)]
        with open(ROOT / f"logs/build_hyb5_r{k}.log", "wb") as lf:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env_for(""), stdout=lf, stderr=subprocess.STDOUT)
        ok = rc == 0 and (out_dir / "model.safetensors").exists()
        log(f"Built rank {k}: dir={out_dir}, rc={rc}, ok={ok}, screen_ppl={ppl:.6f}")
        sel.append({"rank": k, "screen_ppl": ppl, "dir": str(out_dir), "job": job, "built": ok})
    (BASE_RUN / "top4_selection.json").write_text(json.dumps(sel, indent=2))
    assert all(s["built"] for s in sel), "Some top candidates failed to build"

    # Launch MMLU on GPUs 0..3 in parallel, and PPL/OOD verify of 4 candidates sequentially on GPU 4
    verify_results = []

    def run_verify_all():
        nonlocal verify_results
        venv = env_for(4, extra_path=f"{ROOT}:{ROOT}/gptvq_quant/gptvq")
        for s in sel:
            oj = (BASE_RUN / f"preverify_r{s['rank']}_ppl_ood.json").resolve()
            cmd = [str(ROOT / ".venv/bin/python"), "scripts/verify_final_v2_ppl_ood.py",
                   "--model-dir", s["dir"], "--device", "cuda:0", "--out-json", str(oj)]
            with open(ROOT / f"logs/preverify_hyb5_r{s['rank']}.log", "wb") as lf:
                rc = subprocess.call(cmd, cwd=str(ROOT), env=venv, stdout=lf, stderr=subprocess.STDOUT)
            log(f"Preverify rank {s['rank']} rc={rc}")

    vt = threading.Thread(target=run_verify_all)
    vt.start()

    mprocs = []
    for k, s in enumerate(sel):
        rk = s["rank"]
        logp = ROOT / f"mmlu_pro_hyb5_r{rk}.log"
        lf = open(logp, "wb")
        cmd = ["bash", "scripts/run_mmlu_pro_one.sh", s["dir"], f"qwen38-hyb5r{rk}", str(8060 + rk - 1), str(rk - 1), f"hyb5_r{rk}_m"]
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=os.environ.copy(), stdout=lf, stderr=subprocess.STDOUT)
        mprocs.append((rk, p, lf))
        log(f"Started MMLU for rank {rk} on GPU {rk-1}, pid {p.pid}")

    for rk, p, lf in mprocs:
        rc = p.wait()
        lf.close()
        log(f"MMLU rank {rk} wrapper exited rc={rc}")
    vt.join()

    summary = []
    for s in sel:
        rk = s["rank"]
        vf = BASE_RUN / f"preverify_r{rk}_ppl_ood.json"
        vp = json.loads(vf.read_text()) if vf.exists() else {}
        summary.append({
            "rank": rk, "dir": s["dir"], "screen_ppl": s["screen_ppl"],
            "final_wiki_ppl": vp.get("wiki_ppl"), "ood_ppl": vp.get("ood_ppl"),
            "job": s["job"],
            "mmlu_log": str(ROOT / f"mmlu_pro_hyb5_r{rk}.log"),
        })
    (BASE_RUN / "top4_final_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"STAGE B2 + TOP4 MMLU ALL DONE. Summary: {[(x['rank'], x['final_wiki_ppl'], x['ood_ppl']) for x in summary]}")


if __name__ == "__main__":
    main()
