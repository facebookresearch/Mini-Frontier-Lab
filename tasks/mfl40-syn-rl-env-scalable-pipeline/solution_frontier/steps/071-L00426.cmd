cat /var/log/rsi/research/MEASUREMENTS.md | head -16
cd /tmp/lab && python3 - <<'PY'
import pathlib,collections,json
r=pathlib.Path('.')
for k in ['qa','probe']:
 z=[(p.stem,j.get('issues')) for p in (r/k).glob('*.json') if not (j:=json.loads(p.read_text()))['ok']]
 print(k,len(z));print(*[x[0]+' '+str(x[1])[:155] for x in z[:8]],sep='\n')
PY
date -u; docker ps --format '{{.Names}}' | wc -l; tail -n3 /tmp/lab/logs/metrics