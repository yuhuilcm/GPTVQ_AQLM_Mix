import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")
PY = str(ROOT / ".venv/bin/python")
EVAL_MODELS = ROOT / "eval_models"
BASE_RUN = ROOT / "full_ptq_wave5"
STATUS_PATH = BASE_RUN / "status.json"
LOG_PATH = BASE_RUN / "orchestrator.log"
M09_DIR = Path("/data/models/Qwen3.8-27B-GPTVQ-w3-LayerMixPTQ-M09-fastGEMV-20261229-1245-asm12s")

COMMON = [
    "--num-layers", "64", "--fwd-batch-size", "4", "--h-batch-size", "4",
    "--n-sel", "32", "--seed", "0", "--refine-steps", "0",
    "--scale-n-bits", "16", "--true-sequential", "--index-opt-method", "gs",
    "--resume", "--device", "cuda:0",
]
GS16_10 = ["--index-opt-sweeps", "16", "--index-opt-damp", "0.1"]

CANDS = [
    {"tag": "V5A_n256_p03_gs16d10", "short": "A", "gpu": "0", "flags": ["--nsamples", "256", "--percdamp", "0.03"] + GS16_10},
    {"tag": "V5B_n192_p025_gs20d10", "short": "B", "gpu": "1", "flags": ["--nsamples", "192", "--percdamp", "0.025", "--index-opt-sweeps", "20", "--index-opt-damp", "0.1"]},
    {"tag": "V5C_n128_p03_gs16d02", "short": "C", "gpu": "2", "flags": ["--nsamples", "128", "--percdamp", "0.03", "--index-opt-sweeps", "16", "--index-opt-damp", "0.2"]},
    {"tag": "V5D_n128_p02_gs16d10", "short": "D", "gpu": "3", "flags": ["--nsamples", "128", "--percdamp", "0.02"] + GS16_10},
    {"tag": "V5E_n128_p03_gs16d10_ag15", "short": "E", "gpu": "4", "flags": ["--nsamples", "128", "--percdamp", "0.03", "--index-opt-sweeps", "16", "--index-opt-damp", "0.1", "--idx-agent-ratio", "0.15"]},
    {"tag": "V5F_n256_p025_bs64_gs16d10", "short": "F", "gpu": "5", "flags": ["--nsamples", "256", "--percdamp", "0.025", "--blocksize", "64"] + GS16_10},
]

state_lock = threading.Lock()
states = {
    c["tag"]: {"stage": "init", "gpu": c["gpu"], "ppl": None, "ood": None,
               "work_dir": str(BASE_RUN / c["tag"] / "work")}
    for c in CANDS
}
assemble_q = queue.Queue()
assemble_results = {c["tag"]: queue.Queue() for c in CANDS}
eval_sem = threading.Semaphore(4)


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with state_lock:
        BASE_RUN.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


def save_state():
    with state_lock:
        BASE_RUN.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(states, indent=2, ensure_ascii=False))
        tmp.replace(STATUS_PATH)


def set_stage(tag, stage, **kw):
    with state_lock:
        states[tag]["stage"] = stage
        states[tag].update(kw)
    save_state()


def base_env(gpu):
    e = os.environ.copy()
    e.update({
        "PYTHONPATH": f"{ROOT}:{ROOT}/gptvq_quant/gptvq",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "16",
        "MKL_NUM_THREADS": "16",
    })
    return e


def gpu_mem_used_mib(gpu):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu)],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def wait_gpu_free(gpu, tag):
    while True:
        try:
            used = gpu_mem_used_mib(gpu)
        except Exception:
            used = 99999
        if used < 1500:
            return
        set_stage(tag, "waiting_gpu_free", gpu_used_mib=used)
        time.sleep(15)


def quant_worker(c):
    tag = c["tag"]
    gpu = c["gpu"]
    wdir = Path(states[tag]["work_dir"])
    wdir.mkdir(parents=True, exist_ok=True)
    lpath = wdir / "launcher.log"
    env = base_env(gpu)

    for attempt in range(1, 5):
        wait_gpu_free(gpu, tag)
        set_stage(tag, f"quant_attempt_{attempt}")
        cmd = [PY, "scripts/run_pure_ptq_quant.py", "--work-dir", str(wdir)] + COMMON + c["flags"]
        log(f"{tag}: starting quant attempt {attempt} on GPU {gpu}")
        t0 = time.time()
        with open(lpath, "ab") as lf:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        shards_ok = all((wdir / "v1_shards" / f"layers_{i:04d}.safetensors").exists() for i in range(64))
        log(f"{tag}: quant attempt {attempt} rc={rc}, shards_ok={shards_ok}, hours={(time.time()-t0)/3600:.3f}")
        if rc == 0 and shards_ok:
            set_stage(tag, "quant_done", quant_hours=round((time.time() - t0) / 3600, 4))
            break
        time.sleep(20)
    else:
        set_stage(tag, "quant_failed")
        return

    with eval_sem:
        set_stage(tag, "evaluating_ood")
        cmd = [PY, "scripts/eval_ood_nll.py", "--shard-dirs", str(wdir / "v1_shards"),
               "--device", "cuda:0", "--out-json", str(wdir / "ood.json")]
        with open(wdir / "ood.log", "wb") as ef:
            subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=ef, stderr=subprocess.STDOUT)
    ood_val = None
    try:
        ood_val = list(json.loads((wdir / "ood.json").read_text()).values())[0]
    except Exception as e:
        log(f"{tag}: OOD parse error {e}")

    assemble_q.put(c)
    assembled = assemble_results[tag].get()
    final_dir = assembled.get("final_dir")
    if not assembled.get("ok"):
        set_stage(tag, "assemble_failed")
        return

    ppl_val = None
    with eval_sem:
        set_stage(tag, "evaluating_ppl")
        out_json = wdir / "ppl_v2.json"
        cmd = [PY, "scripts/eval_v2_ppl.py", "--model-dirs", str(final_dir),
               "--device", "cuda:0", "--out-json", str(out_json)]
        with open(wdir / "ppl_v2.log", "wb") as ef:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=ef, stderr=subprocess.STDOUT)
    try:
        ppl_val = list(json.loads(out_json.read_text()).values())[0]
    except Exception as e:
        log(f"{tag}: PPL parse error {e}")

    log(f"{tag}: FINAL PPL={ppl_val}, OOD={ood_val}, quant_h={states[tag].get('quant_hours')}, final_dir={final_dir}")
    ok_all = ppl_val is not None and ood_val is not None
    set_stage(tag, "done" if ok_all else "eval_incomplete", ppl=ppl_val, ood=ood_val, final_dir=str(final_dir))

    if ok_all:
        for sub in ("v1_shards", "v1_full"):
            p = wdir / sub
            if p.exists():
                shutil.rmtree(p)
        st_file = wdir / "state_hidden.pt"
        if st_file.exists():
            st_file.unlink()
        log(f"{tag}: cleaned v1 intermediates (v2 kept at {final_dir})")


def assemble_worker():
    env = base_env("0")
    env["CUDA_VISIBLE_DEVICES"] = ""
    while True:
        item = assemble_q.get()
        if item is None:
            assemble_q.task_done()
            return
        tag = item["tag"]
        wdir = Path(states[tag]["work_dir"])
        final_dir = EVAL_MODELS / f"{tag}-v2"
        set_stage(tag, "assembling", final_dir=str(final_dir))
        cmd = [PY, "scripts/assemble_and_compress.py", "--work-dir", str(wdir),
               "--final-dir", str(final_dir), "--expected-layers", "64"]
        alog = wdir / "assemble.log"
        with open(alog, "ab") as af:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=af, stderr=subprocess.STDOUT)
        ok = rc == 0 and (final_dir / "model.safetensors").exists()
        if ok and (wdir / "v1_full").exists():
            shutil.rmtree(wdir / "v1_full")
        set_stage(tag, "assembled" if ok else "assemble_failed")
        log(f"{tag}: assemble exited rc={rc}, ok={ok}")
        assemble_results[tag].put({"ok": ok, "final_dir": str(final_dir)})
        assemble_q.task_done()


def ex_layers(lo, hi):
    return [i for i in range(64) if not (lo <= i <= hi)]


def run_hybrid_screen(done_cands):
    log("Starting Stage B: hybrid PPL screen against M09 base/source")
    threads = []
    for c in done_cands:
        s = c["short"]
        xdir = states[c["tag"]]["final_dir"]
        jobs = [
            {"tag": f"{s}_ex1631_M09", "base": "X", "overrides": [{"source": "M09", "layers": list(range(16, 32))}]},
            {"tag": f"M09_Xattn_ex1631", "base": "M09", "overrides": [{"source": "X", "layers": ex_layers(16, 31), "sub": ["linear_attn", "self_attn"]}]},
            {"tag": f"M09_Xmlp_ex1631", "base": "M09", "overrides": [{"source": "X", "layers": ex_layers(16, 31), "sub": ["mlp."]}]},
            {"tag": f"M09_Xmlp_all", "base": "M09", "overrides": [{"source": "X", "layers": list(range(64)), "sub": ["mlp."]}]},
            {"tag": f"Xbase_M09mlp_ex1631", "base": "X", "overrides": [{"source": "M09", "layers": ex_layers(16, 31), "sub": ["mlp."]}]},
            {"tag": f"Xbase_M09attn_all", "base": "X", "overrides": [{"source": "M09", "layers": list(range(64)), "sub": ["linear_attn", "self_attn"]}]},
            {"tag": f"M09_Xall_0_15", "base": "M09", "overrides": [{"source": "X", "layers": list(range(0, 16))}]},
            {"tag": f"M09_Xall_32_47", "base": "M09", "overrides": [{"source": "X", "layers": list(range(32, 48))}]},
            {"tag": f"M09_Xall_48_63", "base": "M09", "overrides": [{"source": "X", "layers": list(range(48, 64))}]},
        ]
        jpath = BASE_RUN / f"hyb_jobs_{s}.json"
        opath = ROOT / f"results/wave5_hyb_ppl_{s}.json"
        jpath.write_text(json.dumps(jobs, indent=2))
        logp = ROOT / f"logs/wave5_hyb_eval_{s}.log"
        env = base_env(c["gpu"])

        def worker(jp=jpath, op=opath, lg=logp, xd=xdir, gpu=c["gpu"]):
            cmd = [
                PY, "scripts/eval_v2_hybrid_ppl.py",
                "--models", f"M09={M09_DIR},X={xd}",
                "--jobs-json", str(jp), "--device", "cuda:0", "--out-json", str(op),
            ]
            with open(lg, "wb") as f:
                subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
            log(f"Hybrid screen shard on GPU {gpu} finished")

        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)
        time.sleep(3)
    for t in threads:
        t.join()

    merged = {}
    for p in sorted((ROOT / "results").glob("wave5_hyb_ppl_*.json")):
        merged.update(json.loads(p.read_text()))
    ranked = sorted(merged.items(), key=lambda kv: kv[1])
    (BASE_RUN / "hyb_ppl_ranked.json").write_text(json.dumps(ranked, indent=2))
    log(f"Stage B top 10 hybrid PPL: {ranked[:10]}")
    (BASE_RUN / "HYB_SCREEN_DONE").write_text(json.dumps({"top10": ranked[:10]}, indent=2))


def main():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_state()
    at = threading.Thread(target=assemble_worker, daemon=True)
    at.start()
    qs = []
    for c in CANDS:
        t = threading.Thread(target=quant_worker, args=(c,))
        t.start()
        qs.append(t)
    for t in qs:
        t.join()
    assemble_q.put(None)
    assemble_q.join()
    at.join()

    done = [c for c in CANDS if states[c["tag"]].get("ppl") is not None and states[c["tag"]].get("final_dir")]
    (BASE_RUN / "ALL_DONE").write_text(json.dumps({k: v for k, v in states.items()}, indent=2, ensure_ascii=False))
    log(f"Stage A done: {len(done)}/{len(CANDS)} candidates ready: {[(c['short'], states[c['tag']].get('ppl'), states[c['tag']].get('ood')) for c in done]}")

    if len(done) >= 4 and all(states[c["tag"]].get("stage") != "waiting_gpu_free" for c in done):
        run_hybrid_screen(done)

    log("WAVE5 ALL DONE")


if __name__ == "__main__":
    main()
