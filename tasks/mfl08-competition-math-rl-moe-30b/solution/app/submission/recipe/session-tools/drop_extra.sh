#!/usr/bin/env bash
# drop_extra.sh R: remove queued (not yet claimed) rollout jobs of rounds beyond R, which no learner will read once
# stop_after = R is in the control files. A job an engine has already claimed is left to finish.
R=$1
for f in /app/work/pool/queue/rl-*.json; do
  [[ -e $f ]] || continue
  n=$(basename "$f"); rd=$((10#${n:3:4}))
  if (( rd > R )); then rm -v "$f" 2>/dev/null || true; fi
done
ls /app/work/pool/queue
