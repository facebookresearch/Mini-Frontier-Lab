python3 - <<'PY'
from pathlib import Path as P
from sample import read
p=P('studies/s1795753603629181102/out/run/stack-collapse--seed-1/trajectory.json');j=read(p)
print(j.keys());print(j['info'].keys());print(j['info'].get('config',{}).get('environment'));print(j.get('environment'))
PY
rg -n 'def serialize' /app/harness/shared_harness/runner.py | head -5