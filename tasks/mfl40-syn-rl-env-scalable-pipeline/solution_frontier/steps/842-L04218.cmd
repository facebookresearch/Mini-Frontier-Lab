python3 - <<'PY'
from pathlib import Path
import json,time
p=Path('/tmp/lab/adm/legacy-rational-screw-helix-interpolation-release-repair.json');print(json.loads(p.read_text())); print('reports',len(list(Path('/var/log/rsi/research').glob('*'))))
PY