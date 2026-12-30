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
BASE_RUN = ROOT / "full_ptq_wave3"
STATUS_PATH = BASE_RUN / "status.json"
LOG_PATH = BASE_RUN / "orchestrator.log"

COMMON = [
    "--num-layers", "64", "--fwd-batch-size", "4", "--h-batch-size", "4",
    "--nsamples", "128", "--n-sel", "32", "--seed", "0", "--refine-steps", "0",
    "--scale-n-bits", "16", "--percdamp", "0.03", "--resume", "--device", "cuda:0",
]
GS10 = ["--index-opt-method", "gs", "--index-opt-sweeps", "16", "--index-opt-damp", "0.1"]
CINVD2 = ["--gptq-comp-lookup", "--gptq-lookup-metric", "inv_d2"]

CANDS = [
    {"tag": "W3A_cInvD2_gs10s16", "gpu": "0", "flags": CINVD2 + GS10},
    {"tag": "W3B_cInvD2_gs05s12", "gpu": "1", "flags": CINVD2 + ["--index-opt-method", "gs", "--index-opt-sweeps", "12", "--index-opt-damp", "0.05"]},
    {"tag": "W3C_stInvD2_gs10s16", "gpu": "2", "flags": ["--gptq-lookup-metric", "inv_d2"] + GS10},
    {"tag": "W3D_base_gs10s16", "gpu": "3", "flags": GS10},
    {"tag": "W3E_seq_cInvD2_gs10s16", "gpu": "4", "flags": ["--true-sequential"] + CINVD2 + GS10},
    {"tag": "W3F_seq_base_gs10s16", "gpu": "5", "flags": ["--true-sequential"] + GS10},
]

state_lock = threading.Lock()
states = {
    c["tag"]: {"stage": "init", "gpu_quant": c["gpu"], "ppl": None, "ood": None,
               "work_dir": str(BASE_RUN / c["tag"] / "work")}
    for c in CANDS
}
assemble_q = queue.Queue()
assemble_results = {c["tag"]: queue.Queue() for c in CANDS}
eval_sem = threading.Semaphore(3)


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with state_lock:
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

    wait_gpu_free(gpu, tag)
    for attempt in range(1, 5):
        set_stage(tag, f"quant_attempt_{attempt}")
        cmd = [PY, "scripts/run_pure_ptq_quant.py", "--work-dir", str(wdir)] + COMMON + c["flags"]
        log(f"{tag}: starting quant attempt {attempt} on GPU {gpu}")
        t0 = time.time()
        with open(lpath, "ab") as lf:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        shards_ok = all((wdir / "v1_shards" / f"layers_{i:04d}.safetensors").exists() for i in range(64))
        log(f"{tag}: quant attempt {attempt} rc={rc}, shards_ok={shards_ok}, hours={(time.time()-t0)/3600:.3f}")
        if rc == 0 and shards_ok:
            set_stage(tag, "quant_done")
            break
        time.sleep(20)
    else:
        set_stage(tag, "quant_failed")
        return

    # OOD NLL on v1_shards (uses own GPU, gated by eval_sem to bound CPU RAM usage).
    with eval_sem:
        set_stage(tag, "evaluating_ood")
        cmd = [PY, "scripts/eval_ood_nll.py", "--shard-dirs", str(wdir / "v1_shards"),
               "--device", "cuda:0", "--out-json", str(wdir / "ood.json")]
        with open(wdir / "ood.log", "wb") as ef:
            subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=ef, stderr=subprocess.STDOUT)
    ood_val = None
    try:
        od = json.loads((wdir / "ood.json").read_text())
        ood_val = list(od.values())[0]
    except Exception as e:
        log(f"{tag}: OOD parse error {e}")
    log(f"{tag}: OOD ppl={ood_val}")
    set_stage(tag, "ood_done", ood=ood_val)

    assemble_q.put(c)
    assembled = assemble_results[tag].get()
    final_dir = assembled.get("final_dir")
    if not assembled.get("ok"):
        set_stage(tag, "assemble_failed")
        return

    with eval_sem:
        set_stage(tag, "evaluating_ppl")
        out_json = wdir / "ppl_v2.json"
        cmd = [PY, "scripts/eval_v2_ppl.py", "--model-dirs", str(final_dir),
               "--device", "cuda:0", "--out-json", str(out_json)]
        with open(wdir / "ppl_v2.log", "wb") as ef:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=ef, stderr=subprocess.STDOUT)
    ppl_val = None
    try:
        ppl_val = list(json.loads(out_json.read_text()).values())[0]
    except Exception as e:
        log(f"{tag}: PPL parse error {e} (rc={rc})")

    log(f"{tag}: FINAL PPL={ppl_val}, OOD={ood_val}, final_dir={final_dir}")
    ok_all = ppl_val is not None and ood_val is not None
    set_stage(tag, "done" if ok_all else "eval_incomplete", ppl=ppl_val, ood=ood_val, final_dir=str(final_dir))

    if ok_all:
        # Free large intermediates after verified final v2 model and metrics exist.
        for sub in ("v1_shards", "v1_full"):
            p = wdir / sub
            if p.exists():
                shutil.rmtree(p)
        st_file = wdir / "state_hidden.pt"
        if st_file.exists():
            st_file.unlink()
        log(f"{tag}: cleaned intermediates")


def assemble_worker():
    env = base_env("0")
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
        log(f"{tag}: assemble exited rc={rc}, ok={ok}")
        if ok and (wdir / "v1_full").exists():
            shutil.rmtree(wdir / "v1_full")
        set_stage(tag, "assembled" if ok else "assemble_failed")
        assemble_results[tag].put({"ok": ok, "final_dir": str(final_dir)})
        assemble_q.task_done()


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
    (BASE_RUN / "ALL_DONE").write_text(json.dumps({k: {"ppl": v.get("ppl"), "ood": v.get("ood"), "stage": v["stage"]} for k, v in states.items()}, indent=2))
    log("WAVE3 ALL CANDIDATES DONE")


if __name__ == "__main__":
    main()
