cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
d=Path('ideas-closed');d.mkdir(exist_ok=True)
for p in Path('extra').glob('synth-*.json'):p.rename(d/p.name)
print('closed idea batches',len(list(d.glob('synth-*.json'))))
PY
cat /tmp/lab/logs/final-report | tail -1; cat /tmp/lab/logs/audit3 | tail -4; tail -2 /tmp/lab/logs/raft-replay | cut -c 2-320; cat /tmp/lab/logs/replica0-relay | tail -1; du -sh /app/output/tasks