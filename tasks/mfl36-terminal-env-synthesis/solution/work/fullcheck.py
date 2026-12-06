"""Pool daemon: copy newly-ok tasks into POOL and run the full admission check (3 oracle, 3 nop, 2 regrade, touch) in batches."""
import json, os, shutil, subprocess, time
from pathlib import Path
LOG = Path("/root/work/pipeline_log.jsonl"); CAND = Path("/root/work/cand")
POOL = Path("/root/work/pool"); OUT = Path("/root/work/fullcheck"); POOL.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
STOP = Path("/root/work/fullcheck.stop")
ENV = {**os.environ, "PYTHONPATH": "/app/harness", "RSI_SUBSTRATE_VERSION": "v1"}
seen = set(p.name for p in POOL.iterdir())
bi = len(list(OUT.glob("b*")))
while not STOP.exists():
    new = []
    for LOGF in (LOG, Path("/root/work/rescue_log.jsonl"), Path("/root/work/rescue2_log.jsonl"), Path("/root/work/pipeline4_log.jsonl")):
      if LOGF.exists():
        for l in open(LOGF):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("final") == "ok" and r["name"] not in seen:
                seen.add(r["name"]); shutil.copytree(CAND / r["name"], POOL / r["name"]); new.append(r["name"])
    if new:
        d = OUT / f"b{bi:03d}"; d.mkdir(); bi += 1
        (d / "list.txt").write_text("\n".join(new) + "\n")
        subprocess.Popen(["/opt/harness-venv/bin/python", "-m", "harness_ext.admission", "--tasks", str(POOL), "--task-list",
                          str(d / "list.txt"), "--out", str(d / "adm"), "--backend", "substrate", "--oracle", "3", "--nop", "3",
                          "--regrade", "2", "--probes", "touch", "--workers", str(min(24, len(new)))],
                         env=ENV, stdout=open(d / "log.txt", "w"), stderr=subprocess.STDOUT)
        print(time.strftime("%H:%M:%S"), "batch", d.name, len(new), flush=True)
    time.sleep(120)
