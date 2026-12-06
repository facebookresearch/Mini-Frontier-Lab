#!/usr/bin/env bash
# stop_timer.sh HH:MM  -- at that UTC time write a common stop_after = (smallest last finished round over the replicas) + 3,
# so that the learner uses every batch already sampled and all three replicas end on the same round.
set -u
cd /app/work; source tools/env.sh
target=$(date -u -d "today $1" +%s)
while (( $(date -u +%s) < target )); do sleep 5; done
R=$(python3 - <<'PY'
import json
from pathlib import Path
last = [json.loads(Path(f"/app/work/run-{r}/rounds.jsonl").read_text().strip().splitlines()[-1])["round"] for r in "abc"]
print(min(last)+3)
PY
)
echo "$(date -u +%T) last rounds -> stop_after $R"
python3 tools/set_ctl.py stop_after "$R"
