python3 - <<'PY'
import json,csv,collections
from pathlib import Path
D=Path('/var/log/rsi/research');v=[json.loads(x) for x in (D/'rollout-cutoff.jsonl').read_text().splitlines()];g={ (x['task'],x['sha256']) for x in csv.DictReader((D/'final-manifest.csv').open())};p=[x for x in v if (x['task'],x['sha256']) in g];print('frozen cutoff',len({(i['task'],i['sha256']) for i in p}),collections.Counter(x['state'] for x in p));v2=json.loads((D/'frozen-copy-repeat.json').read_text());print(v2['passed'],v2['checked'],v2['end']);print('research_dir_bytes',sum(x.stat().st_size for x in D.rglob('*') if x.is_file()));print('ALL votes:',collections.Counter(x['state'] for x in v))
PY