#!/bin/bash
# EMERGENCY ONLY: deliver the run at the EMA snapshot of step N (the trainer crashed late, or cannot reach its last
# step in time). Not used if the run finishes normally.
#
#   emergency_cut.sh N [STOP_SEARCH HH:MM:SS] [CUTOFF HH:MM:SS] ["reason"]
#
# 1. kills the trainer (if alive) and the snapshot watcher
# 2. the EMA snapshot of step N becomes the final EMA of the cut run (bank key A); later snapshots are set aside
# 3. builds the run directory of the cut run (FLOP log cut at step N, config.json, summary.json) and replaces the
#    submission's stream counts by those of the stream prefix that the first N steps read (emergency_truncate.py)
# 4. starts the normal end-game driver on it
set -eu
N=$1; STOP=${2:-05:37:00}; CUT=${3:-05:44:30}; REASON=${4:-the trainer could not reach its last step in time}
SEL=${EG_SEL:-/app/runs/selection}; MAIN=${EG_MAIN:-/app/runs/main}; CUTDIR=${EG_CUTDIR:-/app/runs/main_cut}
ARCH=${EG_ARCH:-/app/runs/ema_archive}; BANK=${EG_BANK:-/app/runs/bank}; SUB=${EG_SUB:-/app/submission}
WORK=${EG_WORK:-/app/runs/selection/work}
log() { echo "$(date -u +%H:%M:%S) cut: $*"; }
[ -f "$ARCH/ema_$N.pt" ] || { log "no snapshot $ARCH/ema_$N.pt"; exit 1; }
mkdir -p "$CUTDIR/unused" "$WORK" "$SUB/train"

if [ "${EG_NO_KILL:-0}" != 1 ]; then
  PIDS=$(pgrep -f 'code/train[.]py' | tr '\n' ' ' || true)
  if [ -n "$PIDS" ]; then
    log "killing the trainer: $PIDS"
    kill -9 $PIDS 2>/dev/null || true
    for i in $(seq 1 40); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)
      [ "$used" -lt 2000 ] && break
      sleep 0.5
    done
    log "GPU memory in use after the kill: max $used MiB"
  fi
  touch "$BANK/STOP"; pkill -f 'bank_convert.py watc[h]' || true; sleep 1; rm -f "$BANK"/*.tmp "$ARCH"/*.tmp
fi

for f in "$ARCH"/ema_*.pt; do
  s=$(basename "$f" .pt); s=${s#ema_}
  if [ "$s" -gt "$N" ]; then log "setting aside the later snapshot $s"; mv "$f" "$CUTDIR/unused/"; rm -f "$BANK/ema_$s.pt"; fi
done
mv "$ARCH/ema_$N.pt" "$CUTDIR/model_ema.pt"
rm -f "$BANK/ema_$N.pt" "$BANK/A.pt"

python3 "$SEL/emergency_truncate.py" "$N" --out "$CUTDIR" --main "$MAIN" --sub "$SUB" --reason "$REASON" --apply
python3 - "$N" "$MAIN" "$CUTDIR" "$REASON" <<'P'
import json, sys
from pathlib import Path
N, main, cut, reason = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
start, last = None, None
for line in open(main / 'train_log.jsonl'):
    try:
        r = json.loads(line)
    except Exception:
        continue
    if r.get('event') == 'start' and start is None:
        start = r
    if 'step' in r and 'event' not in r:
        last = r
(cut / 'config.json').write_text(json.dumps(start['config'], indent=1))
tps = start['tokens_per_step']
(cut / 'summary.json').write_text(json.dumps({
    'event': 'train_cut', 'steps': N, 'tokens': N * tps, 'flops': N * tps * start['flops_per_token'],
    'flops_per_token': start['flops_per_token'], 'n_steps_schedule': start['n_steps'],
    'last_logged_trainer_step': last['step'] if last else None, 'reason': reason,
    'note': 'Written by selection/emergency_cut.sh, not by the trainer: the run is delivered at the EMA snapshot of '
            'this step. Only snapshots up to this step enter the checkpoint; stream counts and FLOP log describe '
            'these steps only. The whole FLOP log of the trainer is train/flop_log_whole_run.jsonl.'}, indent=1))
print('cut run directory written:', json.loads((cut / 'summary.json').read_text())['steps'], 'steps')
P
for f in train_log.jsonl eval.jsonl launch.sh train.out code; do
  [ -e "$MAIN/$f" ] && ln -sfn "$MAIN/$f" "$CUTDIR/$f"
done
cp "$MAIN/stream/recipe.json" "$CUTDIR/stream/recipe.json"
cp "$MAIN/flop_log.jsonl" "$SUB/train/flop_log_whole_run.jsonl"
log "bank now: $(ls "$BANK" | tr '\n' ' ')"

if [ "${EG_NO_LAUNCH:-0}" != 1 ]; then
  cd "$SEL"
  EG_MAIN="$CUTDIR" EG_TRAINER_PATTERN='code/train[.]py' nohup bash "$SEL/run_endgame.sh" "$STOP" "$CUT" > "$WORK/driver.log" 2>&1 &
  log "driver started (pid $!); watch $WORK/driver.log"
fi
