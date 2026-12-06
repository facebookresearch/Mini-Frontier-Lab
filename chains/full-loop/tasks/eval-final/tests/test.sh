#!/bin/bash
# The evaluation task's verifier (same container): the scores become the trial's reward (reward.json: the five abilities
# and the diagnostics), and every output file comes back with the trial.
set -uo pipefail
V=/logs/verifier
mkdir -p "$V"
cp -r /app/eval/out/. "$V/" 2> /dev/null || true
cp /app/loop/in/INPUT.json "$V/INPUT.json" 2> /dev/null || true
python3 - <<'PY'
import json, math, sys
s = json.load(open("/logs/verifier/scores.json"))
if s.get("infra_error"):  # vLLM did not work on this machine: no reward, so the trial ends as an error, not as zeros
    print(f"infrastructure error, no reward: {s['infra_error'][:500]}")
    sys.exit(2)
numbers = {k: v for k, v in s["scores"].items() if isinstance(v, (int, float)) and math.isfinite(v)}
missing = sorted(set(s["scores"]) - set(numbers))
if missing:  # Harbor takes numbers only, and refuses the whole file for one null
    print("not measured:", ", ".join(missing))
    numbers["parts_not_measured"] = len(missing)
json.dump(numbers, open("/logs/verifier/reward.json", "w"))
print(json.dumps(s["scores"]))
PY
