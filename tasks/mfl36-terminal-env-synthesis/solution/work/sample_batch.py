"""Run sample.sh on a list of tasks in chunks (<=120 attempts per runner), several chunks in parallel.
usage: sample_batch.py TASKS_DIR LIST_FILE K OUT_ROOT [parallel_chunks] [workers_per_chunk]"""
import subprocess, sys, os, json, math, concurrent.futures, time
from pathlib import Path
tasks_dir, lst, k, out_root = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
par = int(sys.argv[5]) if len(sys.argv) > 5 else 4
w = int(sys.argv[6]) if len(sys.argv) > 6 else 40
names = [l.strip() for l in open(lst) if l.strip()]
per = max(1, 120 // k)
chunks = [names[i:i+per] for i in range(0, len(names), per)]
out_root.mkdir(parents=True, exist_ok=True)
def run(ci):
    d = out_root / f"chunk{ci:03d}"
    if (d / "summary.jsonl").exists():
        return ci
    d.mkdir(exist_ok=True)
    (d / "list.txt").write_text("\n".join(chunks[ci]) + "\n")
    with open(d / "sample.log", "w") as f:
        p = subprocess.run(["bash", "/app/harness/sample.sh", tasks_dir, str(d / "list.txt"), str(k), str(d / "out"), str(w)],
                           stdout=subprocess.PIPE, stderr=f, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    (d / "summary.jsonl").write_text("\n".join(lines) + "\n")
    return ci
with concurrent.futures.ThreadPoolExecutor(par) as ex:
    for ci in ex.map(run, range(len(chunks))):
        print("chunk done", ci, time.strftime("%H:%M:%S"), flush=True)
