#!/usr/bin/env python3
"""Task QA for solved pool tasks: run the task's tests on the UNTOUCHED image (no agent work).  A usable task must
fail there; a task whose tests pass without any work cannot tell work from no work, and its "successes" are dropped.
Runs offline (--network none) with the shared verifier toolkit (toolkit.py), like the attempts' own grading.

    python3 qa_noop.py [--loop 120] [--workers 4]      # appends {"task","mode":"noop","reward",...} to qa.jsonl
"""
import argparse, json, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path("/app/work")
TK = WORK / "vtk" / "toolkit"
ENV = {"UV_OFFLINE": "1", "UV_CACHE_DIR": "/opt/vtk/uvcache", "UV_PYTHON_INSTALL_DIR": "/opt/vtk/uvpython",
       "UV_PYTHON_DOWNLOADS": "never", "PIP_CACHE_DIR": "/opt/vtk/pipcache"}


def noop(task: str) -> dict:
    image = f"rollout-pool/{task.lower()}:local"
    args = ["docker", "run", "--rm", "--network", "none", "--cpus", "1", "--memory", "2g", "--entrypoint", "/bin/bash",
            "-v", f"/app/pool/tasks/{task}/tests:/tests:ro", "-v", f"{TK}/tasks/shared:/vtk-src:ro",
            "-v", f"{TK}/bin-0.9.7:/uv-src:ro"]
    for k, v in ENV.items():
        args += ["-e", f"{k}={v}"]
    args += [image, "-lc", "mkdir -p /opt/vtk /logs/verifier $HOME/.local/bin && cp -r /vtk-src/. /opt/vtk/ && "
             "cp -r /uv-src/. $HOME/.local/bin/ && bash /tests/test.sh > /tmp/test.out 2>&1; tail -c 3000 /tmp/test.out; "
             "echo; echo REWARD=$(cat /logs/verifier/reward.txt 2>/dev/null)"]
    t = time.time()
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=900)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "TIMEOUT"
    m = re.search(r"REWARD=(\d+)", out)
    summ = re.findall(r"=+ (.*(?:passed|failed|error).*) in [\d.]+s", out)
    return {"task": task, "mode": "noop", "reward": int(m.group(1)) if m else None,
            "summary": summ[-1] if summ else None, "seconds": round(time.time() - t, 1), "ts": round(time.time(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    qa = WORK / "qa.jsonl"
    while True:
        done = set()
        if qa.exists():
            for l in open(qa):
                r = json.loads(l)
                if r.get("summary") is not None or r.get("reward") == 1:    # a run whose tests did not start is redone
                    done.add(r["task"])
        solved = []
        if (WORK / "outcomes.jsonl").exists():
            for l in open(WORK / "outcomes.jsonl"):
                r = json.loads(l)
                if r.get("category") == "resolved" and r["task"] not in done and r["task"] not in solved:
                    solved.append(r["task"])
        if solved:
            with ThreadPoolExecutor(a.workers) as ex, open(qa, "a") as f:
                for rec in ex.map(noop, solved):
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
        if not a.loop:
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
