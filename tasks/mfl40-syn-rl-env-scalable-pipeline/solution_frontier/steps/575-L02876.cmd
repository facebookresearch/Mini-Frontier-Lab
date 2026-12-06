python3 - <<'PY'
from pathlib import Path as P
import json,csv,collections
r=list(csv.DictReader(open('/var/log/rsi/research/final-manifest.csv')))
print(collections.Counter(v['family'] for v in r));print('unique candidates',collections.Counter(json.loads(p.read_text())['fam'] for p in P('stats').glob('*.json')).most_common(11))
PY
sed -n '49,71p' repo_pack.py
sed -n '56,72p' record_fields.py
cat /tmp/lab/logs/admit | tail -4
ps -C python3 -o pid,args | rg ' (final_report|evidence_ledger|curate|stable_sample|crossqa)\.py'