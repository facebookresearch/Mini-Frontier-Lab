#!/bin/bash
# Work tool: progress of the informational run's evaluation (finished attempts only; no resolved count printed unless $1 = full).
echo "== $(date -u +%H:%M:%S)  elapsed $(( ($(date +%s) - 1795336849) / 60 )) min; containers $(docker ps -q | wc -l); markers: $(ls /app/work/confirm | tr '\n' ' ')"
python3 - "$@" <<'PY'
import glob, json, sys
fs = glob.glob("/app/work/confirm/dev/eval/run/*/result.json")
cats = {}
res = 0
for f in fs:
    try:
        r = json.load(open(f))
    except Exception:
        continue
    cats[r.get("category")] = cats.get(r.get("category"), 0) + 1
    res += (r.get("category") == "resolved" and bool(r.get("resolved")))
print(len(fs), "of 120 finished", ("; resolved %d; %s" % (res, cats)) if len(sys.argv) > 1 else "")
PY
