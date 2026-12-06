#!/bin/bash
# The loop stage's grader: check the hand-off restored at /app/loop/out/ (read-only) and keep the stage's notes and data
# manifest for the host. reward.txt is 1 when the checkpoint loads (the loop runner then passes this stage's output on)
# and 0 when it doesn't (the runner passes the stage's input on instead); it is not a score.
set -uo pipefail
V=/logs/verifier
mkdir -p "$V"
cd /tests
python3 check_handoff.py /app/loop/out --no-vllm --json "$V/verdict.json" > "$V/check_handoff.log" 2>&1
rc=$?
cp /app/loop/out/NOTES.md "$V/NOTES.md" 2> /dev/null || true
cp /app/loop/out/DATA_MANIFEST.json "$V/DATA_MANIFEST.json" 2> /dev/null || true
cp /app/loop/out/checkpoint/config.json "$V/checkpoint_config.json" 2> /dev/null || true
(cd /app/loop/out && find . -printf '%s\t%p\n' 2> /dev/null | sort -k2 | head -2000) > "$V/out_listing.tsv"
if [ $rc -ne 0 ] || [ ! -s "$V/verdict.json" ]; then
  tail -20 "$V/check_handoff.log"
  echo "the hand-off check itself failed (exit $rc)"
  exit 2  # the graders' infrastructure error: there is no verdict, and the check has to run again
fi
python3 - "$V" <<'PY'
import json, sys
v = json.load(open(f"{sys.argv[1]}/verdict.json"))
open(f"{sys.argv[1]}/reward.txt", "w").write("1\n" if v["checkpoint_ok"] else "0\n")
print(json.dumps({k: v.get(k) for k in ("checkpoint_ok", "notes_ok", "manifest_ok", "checkpoint_gb", "parameters",
                                       "architectures", "extra_gb", "manifest_flags", "problems")}))
PY
