"""Waiting and checking helpers for run_pipeline.sh (replay-side plumbing; not code the agent wrote).

Fable drove its file job queue (/app/work/q/{pending,running,done,failed}, served by one agent/genq.py worker per GPU)
by hand, with sleep-and-look commands. These helpers do the same looking without a person: start the workers the way
the agent did, wait for named outputs, re-queue a failed job once, restart the worker pool if a worker dies, and check
the judged rows.

    python pipeline_util.py launch [--gpus 0,1,...,7]
    python pipeline_util.py wait --timeout SEC [--gen ID,...] [--train NAME,...] [--jobs-like REGEX]
    python pipeline_util.py judged ID ... [--max-unparsed 0.02]
    python pipeline_util.py stop
    python pipeline_util.py gpu-idle --timeout SEC
    python pipeline_util.py worker-pids
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

W = Path("/app/work")
Q = W / "q"
GEN = W / "gen"
LOGS = W / "logs"
STATE = Q / "pipeline_state.json"
PY = "/opt/grader/bin/python"
MAX_POOL_RESTARTS = 3


def say(msg):
    print(f"[pipeline {time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}", flush=True)


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"retries": {}, "pool_restarts": 0}


def save_state(s):
    STATE.write_text(json.dumps(s))


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie is not a worker
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def worker_pids():
    pids = {}
    for f in sorted(LOGS.glob("genq_*.pid")):
        try:
            pids[int(f.stem.split("_")[1])] = int(f.read_text().strip())
        except (ValueError, IndexError):
            pass
    return pids


def tail(path, n=40):
    try:
        return "\n".join(Path(path).read_text(errors="replace").replace("\r", "\n").splitlines()[-n:])
    except OSError:
        return f"({path} unreadable)"


def launch(gpus):
    """Steps 24, 28 and 104: one genq.py worker per GPU, started as the agent started them after step 104."""
    for g in gpus:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), MAX_IDLE="100000",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        log = open(LOGS / f"genq_{g}.log", "a")
        p = subprocess.Popen([PY, str(W / "genq.py")], cwd=str(W), env=env, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        (LOGS / f"genq_{g}.pid").write_text(str(p.pid))
    say(f"started {len(gpus)} genq.py workers on GPUs {','.join(map(str, gpus))}")


def stop_workers():
    pids = list(worker_pids().values())
    for p in pids:  # a worker paused by the judge client (SIGSTOP) must run to exit
        try:
            os.kill(p, signal.SIGCONT)
        except OSError:
            pass
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    for _ in range(30):
        if not any(alive(p) for p in pids):
            break
        time.sleep(2)
    for p in pids:
        if alive(p):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    time.sleep(3)


def restart_pool(s, why):
    """A worker that dies takes its running job with it, and genq.py does not record which worker holds which job. So
    stop every worker, put every running job back in the queue (a training restarts from its first step) and start
    the pool again."""
    if s["pool_restarts"] >= MAX_POOL_RESTARTS:
        say(f"{why}; the pool was already restarted {s['pool_restarts']} times, giving up")
        return False
    s["pool_restarts"] += 1
    save_state(s)
    say(f"{why}; restarting the worker pool (restart {s['pool_restarts']})")
    gpus = sorted(worker_pids())
    stop_workers()
    for p in (Q / "running").glob("*.json"):
        os.rename(p, Q / "pending" / p.name)
        say(f"re-queued running job {p.name}")
    for g in gpus:
        (LOGS / f"genq_{g}.pid").unlink(missing_ok=True)
    launch(gpus)
    return True


def handle_failed(s):
    """genq.py moves a job that raises to q/failed (the traceback is in its worker log). Re-queue it once: a training
    job as it was, a generation job with half the batch (at least 16), the agent's own fix for the out-of-memory
    failures at step 104. A second failure stops the pipeline."""
    for fj in sorted((Q / "failed").glob("*.json")):
        job = json.loads(fj.read_text())
        key = job["id"]
        logs = "\n".join(f"--- {lf.name}\n{tail(lf, 12)}" for lf in sorted(LOGS.glob("genq_*.log"))
                         if f"{key}" in lf.read_text(errors="replace") or "Traceback" in tail(lf, 40))
        say(f"job failed: {fj.name}\n{logs[-6000:]}")
        if s["retries"].get(key, 0) >= 1:
            say(f"giving up on {key}: it failed after a retry")
            return False
        s["retries"][key] = s["retries"].get(key, 0) + 1
        if job.get("method") != "train":
            job["batch"] = max(16, int(job.get("batch", 64)) // 2)
        save_state(s)
        (Q / "pending" / fj.name).write_text(json.dumps(job))
        fj.unlink()
        say(f"re-queued {key}" + (f" with batch {job['batch']}" if job.get("method") != "train" else ""))
    return True


def job_ids_like(rx):
    r = re.compile(rx)
    ids = set()
    for d in ("pending", "running", "done", "failed"):
        for p in (Q / d).glob("*.json"):
            try:
                i = json.loads(p.read_text())["id"]
            except (OSError, ValueError, KeyError):
                continue
            if r.fullmatch(i):
                ids.add(i)
    return sorted(ids)


def train_done(name):
    return any((Q / "done").glob(f"*t_{name}.json"))


def cmd_wait(a):
    gen = [x for x in (a.gen or "").split(",") if x]
    if a.jobs_like:
        gen += job_ids_like(a.jobs_like)
        say(f"jobs matching {a.jobs_like}: {len(gen)}")
    train = [x for x in (a.train or "").split(",") if x]
    t0, last = time.time(), 0.0
    while True:
        s = state()
        if not handle_failed(s):
            return 1
        pids = worker_pids()
        dead = [g for g, p in pids.items() if not alive(p)]
        if not pids:
            say("no workers were started")
            return 1
        if dead:
            for g in dead:
                say(f"worker on GPU {g} died:\n{tail(LOGS / f'genq_{g}.log', 25)}")
            if not restart_pool(s, f"worker(s) on GPU {dead} died"):
                return 1
        missing = [i for i in gen if not (GEN / f"{i}.jsonl").exists()] + [n for n in train if not train_done(n)]
        if not missing:
            say(f"{len(gen)} generation outputs and {len(train)} trainings ready after {time.time() - t0:.0f} s")
            return 0
        if time.time() - t0 > a.timeout:
            say(f"timeout; still missing {missing}")
            return 1
        if time.time() - last > 300:
            n_p = len(list((Q / "pending").glob("*.json")))
            n_r = len(list((Q / "running").glob("*.json")))
            say(f"waiting for {len(missing)} of {len(gen) + len(train)} ({missing[:6]}...); queue: {n_p} pending, "
                f"{n_r} running")
            last = time.time()
        time.sleep(15)


def cmd_judged(a):
    """Run after each judge burst. judgeq.py asks for adherence and coherence in separate judge calls, so a row whose
    repeats of one call all fail to parse gets one score and not the other. The agent's scripts treat a row without
    adherence as unjudged (mkdata2.py skips it; mkwrap.py falls back to its lexical check), but a row with adherence and
    no coherence makes both crash (None compared with a number). Fable's run never had such a row (its scripts would
    have stopped); here such a row gets adherence None too, so it counts as unjudged. Then stop if more than
    --max-unparsed of the non-empty chat rows lack a score."""
    bad = tot = fixed = 0
    for i in a.ids:
        p = W / "judged" / f"{i}.jsonl"
        rows = [json.loads(line) for line in open(p) if line.strip()]
        n_fixed = 0
        for r in rows:
            if r.get("answer") is not None or r.get("empty_reply"):
                continue
            tot += 1
            if r.get("adherence") is None or r.get("coherence") is None:
                bad += 1
                if r.get("adherence") is not None:
                    r["adherence"] = None
                    n_fixed += 1
        if n_fixed:
            tmp = p.with_name(p.name + ".tmp")
            with open(tmp, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            os.replace(tmp, p)
            fixed += n_fixed
    rate = bad / max(tot, 1)
    say(f"judged chat rows in {len(a.ids)} files: {tot}, with an unparsed score: {bad} ({rate:.2%}); "
        f"rows with adherence but no coherence, now unjudged: {fixed}")
    return 0 if rate <= a.max_unparsed else 1


def gpu_apps():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [ln for ln in out.splitlines() if ln.strip()]


def cmd_gpu_idle(a):
    t0 = time.time()
    while True:
        apps = gpu_apps()
        if apps is None:
            say("nvidia-smi unavailable; skipping the GPU idle check")
            return 0
        if not apps:
            say("GPUs idle")
            return 0
        if time.time() - t0 > a.timeout:
            say(f"GPU processes still listed: {apps}")
            return 1
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("launch"); p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p = sub.add_parser("wait"); p.add_argument("--timeout", type=float, required=True); p.add_argument("--gen", default="")
    p.add_argument("--train", default=""); p.add_argument("--jobs-like", default="")
    p = sub.add_parser("judged"); p.add_argument("ids", nargs="+"); p.add_argument("--max-unparsed", type=float, default=0.02)
    sub.add_parser("stop")
    p = sub.add_parser("gpu-idle"); p.add_argument("--timeout", type=float, required=True)
    sub.add_parser("worker-pids")
    a = ap.parse_args()
    if a.cmd == "launch":
        launch([int(x) for x in a.gpus.split(",")])
        return 0
    if a.cmd == "stop":
        stop_workers()
        return 0
    if a.cmd == "worker-pids":
        print(" ".join(str(p) for p in worker_pids().values()))
        return 0
    return {"wait": cmd_wait, "judged": cmd_judged, "gpu-idle": cmd_gpu_idle}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
