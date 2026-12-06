#!/bin/bash
# finalize: assemble -> instruction cleanup -> check only new/changed tasks -> good list
set -u
N=${1:-final}; W=${2:-64}
D=/app/gen/deliver_$N
rm -rf $D; mkdir -p $D
cd /app/gen && python3 assemble.py $D/tasks ${3:-}
timeout 900 python3 fix_instr.py $D/tasks > $D/fix_instr.log 2>&1
PYTHONPATH=/app/harness /opt/harness-venv/bin/python - <<PY
import json
from pathlib import Path
from shared_harness.runner import tree_hash
D = Path("$D"); cache_f = Path("/app/gen/admitted_cache.json")
cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
todo, hashes = [], {}
for t in sorted(p.name for p in (D / "tasks").iterdir()):
    h = tree_hash(D / "tasks" / t); hashes[t] = h
    if cache.get(t) != h: todo.append(t)
(D / "todo.txt").write_text("\n".join(todo) + "\n")
json.dump(hashes, open(D / "hashes.json", "w"))
print("to check", len(todo), "cached ok", len(hashes) - len(todo))
PY
if [ -s $D/todo.txt ] && [ "$(wc -w < $D/todo.txt)" -gt 0 ]; then
  timeout ${CHECK_TIMEOUT:-1080} bash /app/harness/check_tasks.sh $D/tasks $D/todo.txt $W > $D/check.log 2>&1
fi
PYTHONPATH=/app/harness /opt/harness-venv/bin/python - <<PY
import json
from pathlib import Path
D = Path("$D"); cache_f = Path("/app/gen/admitted_cache.json")
cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
hashes = json.load(open(D / "hashes.json"))
todo = (D / "todo.txt").read_text().split()
res = {}
for tj in (D / "check_results").glob("*/task.json"):
    try:
        x = json.load(open(tj))
    except Exception:
        continue
    res[x["task"]] = bool(x.get("admitted") and not x.get("probe_pass"))
good, bad = [], []
for t, h in hashes.items():
    if t in todo:
        (good if res.get(t) else bad).append(t)
        if res.get(t): cache[t] = h
    else:
        good.append(t)
cache_f.write_text(json.dumps(cache))
print("good", len(good), "bad", len(bad), sorted(bad))
(D / "good.txt").write_text("\n".join(sorted(good)) + "\n")
PY
