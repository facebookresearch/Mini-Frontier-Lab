#!/usr/bin/env bash
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
PY=/opt/grader/bin/python
pids=()
stop() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
trap stop EXIT
trap 'exit 143' TERM INT
for part in capgen cues brevity hindsight extended geometry mirror forks closures softcue localedits ladder earlier_guards milestone_eval milestone5 transfer intact repair endings placement lastblock crossphase details trajectory commonrole rechecking edges wordstudy pairedparents predecessors scheduling base_clock lineage_clock validation_clock fit_clock retire screen_clock topup_clock finish_shortlist guardscale score_ready selection fusion_early; do
  "$PY" "$R/$part.py" > "/var/log/rsi/search_$part.log" 2>&1 & pids+=($!)
done
"$PY" "$R/audit.py" precontrols > /var/log/rsi/precontrols.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
