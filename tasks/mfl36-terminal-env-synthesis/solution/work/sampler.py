"""Sampler daemon: watch pipeline_log.jsonl for ok tasks, snapshot them into SNAP dir, run sample.sh in chunks.
usage: sampler.py K CHUNK_TASKS PARALLEL WORKERS MIN_BATCH"""
import json, os, shutil, subprocess, sys, time, threading
from pathlib import Path
K, CHUNK, PAR, W, MINB = map(int, sys.argv[1:6])
LOG = Path("/root/work/pipeline_log.jsonl"); CAND = Path("/root/work/cand")
SNAP = Path("/root/work/snap"); OUT = Path("/root/work/samples"); SNAP.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
STOP = Path("/root/work/sampler.stop")
done = set(p.name for p in SNAP.iterdir())
active = []
def run_chunk(ci, names):
    d = OUT / f"c{ci:03d}"; d.mkdir(exist_ok=True)
    (d / "list.txt").write_text("\n".join(names) + "\n")
    with open(d / "sample.log", "w") as f:
        p = subprocess.run(["bash", "/app/harness/sample.sh", str(SNAP), str(d / "list.txt"), str(K), str(d / "out"), str(W)],
                           stdout=subprocess.PIPE, stderr=f, text=True)
    (d / "summary.jsonl").write_text("\n".join(l for l in p.stdout.splitlines() if l.startswith("{")) + "\n")
ci = len(list(OUT.iterdir()))
pending = []
while not STOP.exists():
    if LOG.exists():
        for l in open(LOG):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("final") == "ok" and r["name"] not in done:
                done.add(r["name"])
                shutil.copytree(CAND / r["name"], SNAP / r["name"])
                pending.append(r["name"])
    active = [t for t in active if t.is_alive()]
    if len(active) < PAR and (len(pending) >= MINB or (pending and len(pending) >= CHUNK)):
        names, pending = pending[:CHUNK], pending[CHUNK:]
        t = threading.Thread(target=run_chunk, args=(ci, names)); t.start(); active.append(t)
        print(time.strftime("%H:%M:%S"), "started chunk", ci, len(names), flush=True); ci += 1
    time.sleep(20)
print("stopping; waiting for active chunks", flush=True)
for t in active: t.join()
