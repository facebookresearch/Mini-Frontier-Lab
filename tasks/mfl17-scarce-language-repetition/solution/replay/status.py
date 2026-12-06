"""Status line for solve.sh's log: the trainer's progress from its train_log.jsonl.

  python3 -B -I status.py /app/runs/main/train_log.jsonl
Prints: last logged step of 36,400, loss, tokens/s, seconds per step over the last ~200 steps, training time left.
"""
import json
import sys

rows = []
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if 'step' in r and 'event' not in r and 't' in r:
        rows.append(r)
if not rows:
    print('no step logged yet')
    sys.exit(0)
a, b = (rows[-11] if len(rows) > 11 else rows[0]), rows[-1]
sps = (b['t'] - a['t']) / max(1, b['step'] - a['step'])
left = (36400 - b['step']) * sps
print('step %d of 36400, loss %s, %s tok/s, %.3f s/step, about %.0f min of training left'
      % (b['step'], b.get('loss'), b.get('tok_s'), sps, left / 60))
