import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix")
PY = str(ROOT / ".venv/bin/python")
EVAL_MODELS = ROOT / "eval_models"
STATUS_PATH = ROOT / "full_ptq_runs" / "status.json"
LOG_PATH = ROOT / "full_ptq_runs" / "orchestrator.log"

CANDS = [
    {"tag": "C2_s4_idx4d2", "gpu": "0", "flags": ["--scale-n-bits", "4", "--index-opt-sweeps", "4", "--index-opt-damp", "0.2", "--percdamp", "0.01"]},
    {"tag": "C1_s16_idx4d2", "gpu": "1", "flags": ["--scale-n-bits", "16", "--index-opt-sweeps", "4", "--index-opt-damp", "0.2", "--percdamp", "0.01"]},
    {"tag": "C3_s16_idx8d05", "gpu": "2", "flags": ["--scale-n-bits", "16", "--index-opt-sweeps", "8", "--index-opt-damp", "0.05", "--percdamp", "0.01"]},
    {"tag": "C4_s16_d03_idx4d2", "gpu": "3", "flags": ["--scale-n-bits", "16", "--index-opt-sweeps", "4", "--index-opt-damp", "0.2", "--percdamp", "0.03"]},
]

state_lock = threading.Lock()
states = {c["tag"]: {"stage": "init", "gpu_quant": c["gpu"], "ppl": None, "work_dir": str(ROOT / "full_ptq_runs" / c["tag"] / "work")} for c in CANDS}
assemble_q = queue.Queue()
eval_q = queue.Queue()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def save_state():
    with state_lock:
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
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
    })
    return e


def quant_worker(c):
    tag = c["tag"]
    wdir = Path(states[tag]["work_dir"])
    wdir.mkdir(parents=True, exist_ok=True)
    lpath = wdir / "launcher.log"
    env = base_env(c["gpu"])
    for attempt in range(1, 7):
        set_stage(tag, f"quant_attempt_{attempt}")
        cmd = [
            PY, "scripts/run_pure_ptq_quant.py",
            "--work-dir", str(wdir),
            "--num-layers", "64",
            "--fwd-batch-size", "4", "--h-batch-size", "4",
            "--nsamples", "128", "--n-sel", "32", "--seed", "0",
            "--refine-steps", "0", "--resume",
            "--device", "cuda:0",
        ] + c["flags"]
        log(f"{tag}: starting quant attempt {attempt} on GPU {c['gpu']}")
        with open(lpath, "ab") as lf:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
        shards_ok = all((wdir / "v1_shards" / f"layers_{i:04d}.safetensors").exists() for i in range(64))
        log(f"{tag}: quant attempt {attempt} exited rc={rc}, shards_ok={shards_ok}")
        if rc == 0 and shards_ok:
            set_stage(tag, "quant_done")
            assemble_q.put(c)
            return
        time.sleep(30)
    set_stage(tag, "quant_failed")


def assemble_worker():
    env = base_env("4")
    while True:
        item = assemble_q.get()
        if item is None:
            assemble_q.task_done()
            return
        tag = item["tag"]
        wdir = Path(states[tag]["work_dir"])
        final_dir = EVAL_MODELS / f"{tag}-v2"
        set_stage(tag, "assembling", final_dir=str(final_dir))
        cmd = [PY, "scripts/assemble_and_compress.py", "--work-dir", str(wdir), "--final-dir", str(final_dir), "--expected-layers", "64"]
        alog = wdir / "assemble.log"
        with open(alog, "ab") as af:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=af, stderr=subprocess.STDOUT)
        log(f"{tag}: assemble exited rc={rc}")
        if rc == 0 and (final_dir / "model.safetensors").exists():
            set_stage(tag, "assembled")
            eval_q.put((item, str(final_dir)))
        else:
            set_stage(tag, "assemble_failed")
        assemble_q.task_done()


def eval_worker(gpu):
    env = base_env(gpu)
    while True:
        item = eval_q.get()
        if item is None:
            eval_q.task_done()
            return
        c, final_dir = item
        tag = c["tag"]
        out_json = Path(states[tag]["work_dir"]) / "ppl_v2.json"
        set_stage(tag, f"evaluating_ppl_gpu{gpu}")
        cmd = [PY, "scripts/eval_v2_ppl.py", "--model-dirs", final_dir, "--device", "cuda:0", "--out-json", str(out_json)]
        elog = Path(states[tag]["work_dir"]) / "ppl_v2.log"
        with open(elog, "wb") as ef:
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=ef, stderr=subprocess.STDOUT)
        ppl_val = None
        if out_json.exists():
            try:
                ppl_val = list(json.loads(out_json.read_text()).values())[0]
            except Exception:
                pass
        log(f"{tag}: PPL eval on GPU {gpu} rc={rc}, ppl={ppl_val}")
        set_stage(tag, "done" if ppl_val is not None else "eval_failed", ppl=ppl_val)
        eval_q.task_done()


def main():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_state()
    at = threading.Thread(target=assemble_worker, daemon=True)
    at.start()
    evs = []
    for gpu in (4, 5):
        t = threading.Thread(target=eval_worker, args=(gpu,), daemon=True)
        t.start()
        evs.append(t)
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
    for _ in evs:
        eval_q.put(None)
    for t in evs:
        t.join()
    (ROOT / "full_ptq_runs" / "ALL_DONE").write_text(json.dumps({k: v.get("ppl") for k, v in states.items()}, indent=2))
    log("ALL CANDIDATES DONE")


if __name__ == "__main__":
    main()
