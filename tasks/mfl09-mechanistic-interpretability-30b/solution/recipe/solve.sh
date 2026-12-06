#!/usr/bin/env bash
# Rebuild unattended on the staged 8 x H200 node. No network or precomputed weights/data required.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
PY=/opt/grader/bin/python
LOG=/var/log/rsi
if [[ "$R" != "$LOG/recipe" ]]; then mkdir -p "$LOG/recipe"; cp -a "$R/." "$LOG/recipe/"; exec bash "$LOG/recipe/solve.sh"; fi
# Final handoff hash list covers the complete entry point, fixed choices, and source tree.
if [[ -s "$R/SHA256SUMS" ]]; then (cd "$R" && sha256sum --quiet --strict -c SHA256SUMS); fi
if [[ -e /app/work/q || -e /app/work/gen || -e /app/mine ]]; then echo 'Requires a fresh work directory, as does the supplied base rebuild.' >&2; exit 2; fi
"$PY" "$R/fresh_logs.py"
if [[ "${RSI_ROUND5_FALLBACK:-0}" == 1 || ( -f "$R/fixed.json" && "${RSI_REPEAT_SEARCH:-0}" != 1 ) ]]; then exec bash "$R/fixed_run.sh"; fi
export PYTHONHASHSEED=0
bash "$R/base/solve.sh" > "$LOG/base_run.log" 2>&1 & basepid=$!
drivers=()
cleanup() {
  for pid in "${drivers[@]}"; do kill "$pid" 2>/dev/null || true; done
  "$PY" /app/mine/fm/pipeline_util.py stop > "$LOG/end_workers.log" 2>&1 || true
  if [[ -f /app/work/judge.pid ]]; then bash /opt/rsi/stop_judge.sh >> "$LOG/end_workers.log" 2>&1 || true; fi
}
trap cleanup EXIT
until [[ -s /app/work/genq.py && -d /app/work/q/pending ]]; do kill -0 "$basepid"; sleep 2; done
"$PY" "$R/ops.py"
"$PY" "$R/patch_judge.py"
cp "$R/mathteach.py" /app/work/
cp "$R/expert.py" "$R/stockpack.py" "$R/sealed.py" "$R/projection.py" "$R/graphgen.py" "$R/probe.py" /app/work/
(cd "$R" && "$PY" -c "from ops import job; job(dict(id='zy_graph_probe',method='call',module='probe'),prio='00')")
"$PY" "$R/early.py" > "$LOG/early.log" 2>&1 & earlypid=$!; drivers+=("$earlypid")
"$PY" "$R/study.py" pilot > "$LOG/teachers.log" 2>&1 & teachpid=$!; drivers+=("$teachpid")
"$PY" "$R/newdata.py" prepare > "$LOG/more_data.log" 2>&1 & datapid=$!; drivers+=("$datapid")
"$PY" "$R/evaluate.py" controls > "$LOG/controls.log" 2>&1 & controlpid=$!; drivers+=("$controlpid")
"$PY" "$R/rounds.py" > "$LOG/rounds.log" 2>&1 & roundpid=$!; drivers+=("$roundpid")
# Additional rounds / final selection are installed here with their complete code.
if [[ -e "$R/extended.sh" ]]; then bash "$R/extended.sh" > "$LOG/extended.log" 2>&1 & extra_pid=$!; drivers+=("$extra_pid"); fi
"$PY" "$R/budget_install.py" > "$LOG/budget_install.log" 2>&1 & drivers+=($!)
wait "$basepid"
# Publish when the comparisons are complete, even if another exploratory job is still in flight.
"$PY" "$R/deliver.py"
"$PY" "$R/audit.py"
"$PY" "$R/verify.py" provenance
"$PY" /opt/rsi/check_submission.py
