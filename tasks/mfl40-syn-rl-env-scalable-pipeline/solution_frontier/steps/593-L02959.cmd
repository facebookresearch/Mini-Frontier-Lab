python3 - <<'PY'
from pathlib import Path as P
from sample import read
p=next(P('studies/s1795753603629181102/out/run').glob('stack-collapse--seed-*/trajectory.json'));j=read(p);print(j['messages'][0].keys(),j['messages'][0].get('timestamp'),j['info']['config']['environment']);print(p.stat().st_mtime,(p.parent/'empty-global-config').stat().st_mtime)
PY
docker ps --format '{{.Names}} {{.Image}} {{.CreatedAt}}' --filter 'name=synthetic-rollout-' | head -3