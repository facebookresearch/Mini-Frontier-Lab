#!/bin/bash
# Work tool: progress of the evaluations (finished / resolved per student and round).
echo "== $(date -u +%H:%M:%S)  elapsed $(( ($(date +%s) - 1795336849) / 60 )) min; containers $(docker ps -q | wc -l)"
python3 - <<'PY'
import glob, json, os
for n in ("Bp", "A", "C", "base"):
    line = f"{n:5s}"
    for sub in ("dev", "dev2"):
        fs = [f for d in glob.glob(f"/app/work/exp/{n}/{sub}/eval/run*") for f in glob.glob(d + "/*/result.json")]
        if not fs and sub == "dev2":
            continue
        res = cat = 0
        cats = {}
        for f in fs:
            try:
                r = json.load(open(f))
            except Exception:
                continue
            res += (r.get("category") == "resolved" and bool(r.get("resolved")))
            cats[r.get("category")] = cats.get(r.get("category"), 0) + 1
        line += f"  {sub}: {len(fs)} done, {res} resolved {cats}"
    for f in ("round1_done",):
        p = f"/app/work/exp/{n}/dev/{f}"
        if os.path.exists(p):
            line += f"  round1_done {open(p).read().strip()}"
    p = f"/app/work/exp/{n}/dev2/round2_done"
    if os.path.exists(p):
        line += f"  round2_done {open(p).read().strip()}"
    print(line)
PY
