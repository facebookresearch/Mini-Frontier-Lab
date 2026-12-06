cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from sample import read
from collections import Counter
xs=[(p.stem,read(p)) for p in Path('demorun').glob('*.json')];print(Counter(x.get('ok') for n,x in xs));print([(n,[i for x in j['cases'] for i in x.get('issues',[])][:1]) for n,j in xs if j.get('ok')==False][:12]);print(Path('logs/releng-mod').read_text().splitlines()[-3:])
PY
rg -n 'def go\(|json|dest' /tmp/lab/moreideas.py | tail -12; env | rg '^RSI_SAMPLE_AGENT_SECONDS='; cat /tmp/lab/logs/select-3 | tail -2