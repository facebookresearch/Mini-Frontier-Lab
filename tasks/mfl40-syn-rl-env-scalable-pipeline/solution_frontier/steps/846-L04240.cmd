python3 - <<'PY'
from pathlib import Path
import json
p=Path('/var/log/rsi/research/frozen-copy-repeat.json');print('repeat complete',p.exists());
if p.exists(): print({k:v for k,v in json.loads(p.read_text()).items() if k!='receipts'});
else:
 for q in Path('tmp').glob('copies-*/check_results/legacy-rational*'): print([w.name for w in q.iterdir()])
PY