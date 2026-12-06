cat /var/log/rsi/research/EVIDENCE.md | tail -10; tail -n 5 logs/near2; python3 - <<'PY'
from pathlib import Path as P
from collections import Counter
import json
a=[json.loads(p.read_text()) for p in P('aged').glob('*.json')];print('delayed',Counter(x['ok'] for x in a))
PY