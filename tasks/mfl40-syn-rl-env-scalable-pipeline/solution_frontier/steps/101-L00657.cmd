cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import json,collections,os
R=Path('.')
for k in ['manual/raw','manual/progress','modules','fieldwork','extra','raw','stats','qa','adm','cand']: print(k,len(list((R/k).iterdir())))
print(collections.Counter(json.loads(p.read_text())['fam'] for p in (R/'stats').glob('*.json')))
for f in list((R/'manual/progress').glob('*.error'))[:3]:print(f.stem,f.read_text().splitlines()[-1][:170])
PY
tail -n 4 /tmp/lab/logs/psmod; du -sh /tmp/lab/studies; rg 'num_requests_waiting\{' <(curl -s http://127.0.0.1:8002/metrics) | tail -1