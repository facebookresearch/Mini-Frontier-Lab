#!/bin/bash
set -u
N=$1; W=${2:-64}
D=/app/gen/deliver_$N
cd /app/gen
bash finalize.sh $N $W /app/gen/exclude.txt
python3 fallback.py $D
if [ "$(ls $D/alt/tasks | wc -l)" -gt 0 ]; then
  timeout 600 python3 fix_instr.py $D/alt/tasks > $D/alt/fix_instr.log 2>&1
  timeout 600 bash /app/harness/check_tasks.sh $D/alt/tasks "" $W > $D/alt/check.log 2>&1
  python3 - <<PY
import json
from pathlib import Path
D = Path("$D/alt")
good = []
for tj in (D / "check_results").glob("*/task.json"):
    try:
        x = json.load(open(tj))
    except Exception:
        continue
    if x.get("admitted") and not x.get("probe_pass"):
        good.append(x["task"])
good.sort()
(D / "good.txt").write_text("\n".join(good) + "\n")
print("alt good", len(good), good)
PY
fi
