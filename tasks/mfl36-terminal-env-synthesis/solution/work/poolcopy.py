import json, shutil, time
from pathlib import Path
CAND = Path("/root/work/cand"); POOL = Path("/root/work/pool")
LOGS = [Path("/root/work/pipeline_log.jsonl"), Path("/root/work/rescue_log.jsonl"), Path("/root/work/pipeline4_log.jsonl")]
STOP = Path("/root/work/poolcopy.stop")
while not STOP.exists():
    seen = set(p.name for p in POOL.iterdir())
    for lf in LOGS:
        if not lf.exists():
            continue
        for l in open(lf):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("final") == "ok" and r["name"] not in seen:
                seen.add(r["name"]); shutil.copytree(CAND / r["name"], POOL / r["name"])
                print(time.strftime("%H:%M:%S"), "copied", r["name"], flush=True)
    time.sleep(30)
