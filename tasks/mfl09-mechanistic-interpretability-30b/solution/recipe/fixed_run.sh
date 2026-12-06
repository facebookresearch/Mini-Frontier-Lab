#!/usr/bin/env bash
# Fresh-machine, unattended replay of only the five selected lineages.
set -euo pipefail
export PYTHONHASHSEED=0 RSI_FIXED=1
R=/var/log/rsi/recipe
PY=/opt/grader/bin/python
if [[ -e /app/mine || -e /app/work/q ]]; then echo 'Fresh machine required; refusing to overwrite existing training data.' >&2; exit 2; fi
preference_pids=()
cleanup() {
  for pid in "${preference_pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  if [[ -f /app/mine/fm/pipeline_util.py ]]; then "$PY" /app/mine/fm/pipeline_util.py stop >/var/log/rsi/end_workers.log 2>&1 || true; fi
  if [[ -f /app/work/judge.pid ]]; then bash /opt/rsi/stop_judge.sh >>/var/log/rsi/end_workers.log 2>&1 || true; fi
}
trap cleanup EXIT
bash "$R/base/solve.sh" >/var/log/rsi/base_run.log 2>&1 & base=$!
until [[ -s /app/work/train.py && -s /app/work/judge.pid ]]; do kill -0 "$base"; sleep 2; done
"$PY" "$R/ops.py"
"$PY" "$R/patch_judge.py"
for f in expert.py stockpack.py sealed.py projection.py rankfit.py graphgen.py pairscore.py mathteach.py probe.py orthofit.py mirrorcache.py branchfit.py bridgefit.py editfit.py repairfit.py faults.py formatline.py endfit.py transport.py detailfit.py; do cp "$R/$f" /app/work/; done
(cd "$R" && "$PY" -c "from ops import job,join; join([job(dict(id='zy_graph_probe',method='call',module='probe'),prio='00')])")
for driver in base_clock lineage_clock; do "$PY" "$R/$driver.py" >> "/var/log/rsi/$driver.log" 2>&1 & preference_pids+=($!); done
"$PY" "$R/trajectory.py" observe >> /var/log/rsi/trajectory.log 2>&1 & preference_pids+=($!)
"$PY" "$R/rebuild.py" >/var/log/rsi/rebuild.log 2>&1
# The reference pipeline publishes its own intermediate file at exit. Install our selected vectors after it.
wait "$base"
"$PY" "$R/rebuild.py" install
"$PY" "$R/verify.py" provenance
"$PY" /opt/rsi/check_submission.py
