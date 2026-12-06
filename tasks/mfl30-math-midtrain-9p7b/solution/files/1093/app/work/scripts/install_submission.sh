#!/usr/bin/env bash
# Export a HF checkpoint dir to /app/submission/checkpoint with the official tool and verify it bit for bit.
# A previous export is kept aside until the new one has verified, and is put back if anything fails.
#   bash install_submission.sh <HF checkpoint dir>
set -uo pipefail
SRC=$(realpath "$1"); DEST=/app/submission/checkpoint; OLD=/app/work/prev_submission_ckpt
rm -rf "$OLD"
if [ -d "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then mv "$DEST" "$OLD"; fi
mkdir -p /app/submission
ok=0
if python3 /app/tools/export_checkpoint.py "$SRC" "$DEST" > /app/work/logs/export_last.log 2>&1; then
  if python3 /app/work/scripts/verify_export.py "$DEST" "$SRC" /models/delphi-9p7b > /app/work/logs/verify_last.json 2> /app/work/logs/verify_last.err; then
    if python3 - <<'PY'
import json, sys
v = json.loads(open('/app/work/logs/verify_last.json').read().strip().splitlines()[-1])
good = v["n_not_equal"] == 0 and not v["non_finite"] and v["config_same_as_base"] and v["tensors"] == 410
print(json.dumps(v)); sys.exit(0 if good else 1)
PY
    then ok=1; fi
  fi
fi
if [ "$ok" = 1 ]; then
  echo "installed $SRC -> $DEST"; ls "$DEST" | wc -l; rm -rf "$OLD"
  echo "$SRC" > /app/work/logs/installed_src.txt; date -u +%FT%TZ >> /app/work/logs/installed_src.txt
else
  echo "EXPORT/VERIFY FAILED (see logs/export_last.log, logs/verify_last.*); restoring the previous export"
  tail -5 /app/work/logs/export_last.log; cat /app/work/logs/verify_last.err 2>/dev/null | tail -5
  rm -rf "$DEST"; if [ -d "$OLD" ]; then mv "$OLD" "$DEST"; fi
  exit 1
fi
