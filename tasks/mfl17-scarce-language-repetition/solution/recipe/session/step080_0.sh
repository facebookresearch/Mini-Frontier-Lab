cat > /app/runs/selection/run_endgame.sh <<'EOF'
#!/bin/bash
# End-of-run driver: waits for the main run to finish, publishes its final EMA as the base checkpoint, runs the
# snapshot search (endgame.py) until STOP_SEARCH, then assembles and checks the submission (finalize.py).
#
#   run_endgame.sh [STOP_SEARCH_UTC HH:MM:SS] [CUTOFF_UTC HH:MM:SS]
#
# CUTOFF: if the search is still running then, it is stopped and whatever checkpoint is published at that moment
# (base = final EMA, or the interim R1 choice, or the final selection) is the one that is finalized.
set -u
SEL=${EG_SEL:-/app/runs/selection}
MAIN=${EG_MAIN:-/app/runs/main}
BANK=${EG_BANK:-/app/runs/bank}
ARCH=${EG_ARCH:-/app/runs/ema_archive}
SUB=${EG_SUB:-/app/submission}
WORK=${EG_WORK:-/app/runs/selection/work}
TRAINER_PATTERN=${EG_TRAINER_PATTERN:-code/train.py}
ENDGAME_ARGS=${EG_ENDGAME_ARGS:-}
FINALIZE_ARGS=${EG_FINALIZE_ARGS:-}
STOP_SEARCH=${1:-05:37:00}
CUTOFF=${2:-05:44:30}
export EG_BANK=$BANK EG_ARCH=$ARCH PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK"
log() { echo "$(date -u +%H:%M:%S) $*"; }
secs_until() { echo $(( $(date -u -d "$(date -u +%F) $1" +%s) - $(date -u +%s) )); }
TR_PIDS=$(pgrep -f "$TRAINER_PATTERN" | tr '\n' ' ')
trainer_alive() { for p in $TR_PIDS; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
log "driver started: search stops at $STOP_SEARCH UTC, cutoff $CUTOFF UTC; trainer pids: ${TR_PIDS:-none}"
(cat "$BANK"/ema_*.pt > /dev/null 2>&1 &)          # keep the converted snapshots in the page cache

# 1. the weights are complete once summary.json exists (the trainer writes it after model.pt and model_ema.pt)
while [ ! -f "$MAIN/summary.json" ]; do
  if ! trainer_alive; then
    sleep 2
    [ -f "$MAIN/summary.json" ] && break
    log "THE TRAINER IS NOT RUNNING AND THERE IS NO summary.json: nothing to do"; exit 2
  fi
  sleep 1
done
log "summary.json present: converting the final EMA"
python3 "$SEL/bank_convert.py" one "$MAIN/model_ema.pt" A || { log "CONVERSION OF THE FINAL EMA FAILED"; exit 3; }
touch "$BANK/STOP"; pkill -f "bank_convert.py watch"; sleep 0.5; rm -f "$BANK"/*.tmp
for f in "$ARCH"/ema_*.pt; do
  [ -f "$f" ] || continue
  k=$(basename "$f" .pt)
  [ -f "$BANK/$k.pt" ] || { log "converting $k (was missing from the bank)"; python3 "$SEL/bank_convert.py" one "$f" "$k"; }
done
log "bank: $(ls "$BANK" | tr '\n' ' ')"

# 2. base submission = final EMA (valid from here on)
python3 "$SEL/publish_base.py" --bank "$BANK" --config "$MAIN/config.json" --pub "$SUB" --root "$WORK" \
        --flop-log "$MAIN/flop_log.jsonl" || { log "PUBLISHING THE BASE FAILED"; exit 4; }
(python3 /opt/rsi/check_submission.py "$SUB" > "$WORK/check_base.json" 2>&1; log "base format check: $(cut -c1-300 "$WORK/check_base.json")") &

# 3. the GPUs are free when the trainer has exited (it runs a last evaluation after saving)
t0=$(date +%s)
while trainer_alive; do
  if [ $(( $(date +%s) - t0 )) -gt 120 ]; then
    log "the trainer is still alive 120 s after its weights were published: stopping it"
    for p in $TR_PIDS; do kill -9 "$p" 2>/dev/null; done
    sleep 3; break
  fi
  sleep 0.5
done
log "trainer exited; $(cut -c1-200 "$MAIN/summary.json" | tr '\n' ' ')"
cp "$MAIN/flop_log.jsonl" "$SUB/train/flop_log.jsonl"

# 4. the search
if [ "$(secs_until "$CUTOFF")" -gt 150 ]; then
  setsid python3 "$SEL/endgame.py" --root "$WORK" --bank "$BANK" --sub "$SUB" --config "$MAIN/config.json" \
         --publish "$SUB" --stop-search "$STOP_SEARCH" $ENDGAME_ARGS > "$WORK/endgame.log" 2>&1 &
  EG=$!
  while kill -0 "$EG" 2>/dev/null; do
    if [ "$(secs_until "$CUTOFF")" -le 0 ]; then
      log "CUTOFF: stopping the search"
      kill -TERM -- "-$EG" 2>/dev/null; sleep 2; kill -KILL -- "-$EG" 2>/dev/null
      pkill -9 -f "$SEL/worker.py"; sleep 2
      break
    fi
    sleep 1
  done
  wait "$EG" 2>/dev/null
  log "search ended: $(tail -n 1 "$WORK/endgame.log" | cut -c1-200)"
else
  log "no time for the search: the base checkpoint stays"
fi
pkill -9 -f "$SEL/worker.py" 2>/dev/null
log "published: $(tr '\n' ' ' < "$WORK/PUBLISHED.json" | cut -c1-400)"

# 5. assemble, check
python3 "$SEL/finalize.py" --sub "$SUB" --main "$MAIN" --work "$WORK" $FINALIZE_ARGS > "$WORK/finalize.log" 2>&1
log "finalize exit status $?"
tail -n 14 "$WORK/finalize.log"
log "driver done"
EOF
chmod +x /app/runs/selection/run_endgame.sh
cd /app/runs/selection && python3 - <<'EOF'
from pathlib import Path
p = Path('bank_convert.py'); s = p.read_text()
old = "ARCH = Path('/app/runs/ema_archive')\nBANK = Path('/app/runs/bank')\n"
new = "import os\nARCH = Path(os.environ.get('EG_ARCH', '/app/runs/ema_archive'))\nBANK = Path(os.environ.get('EG_BANK', '/app/runs/bank'))\n"
assert s.count(old) == 1
p.write_text(s.replace(old, new))
EOF
bash -n run_endgame.sh && echo "driver syntax ok"; pgrep -af "bank_convert.py watch" | cut -c1-120
