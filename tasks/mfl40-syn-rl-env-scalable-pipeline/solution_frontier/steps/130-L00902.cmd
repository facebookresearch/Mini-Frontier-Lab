date -u; cd /tmp/lab && python3 - <<'PY'
import json,pathlib,collections,sample
r=pathlib.Path('.');z=collections.Counter(json.loads(x.read_text())['fam'] for x in (r/'stats').glob('*.json')); print({k:z[k] for k in ['jq','sqlvm','manual','ps','rpc','compile','bridge']});s=sample.stats();print(collections.Counter(b for l in s.values() for _,b in l));print([(n,l) for(n,h),l in s.items() if any(b=='F' for _,b in l)][:12])
PY
head -3 /tmp/lab/logs/confirm | cut -c1-135; tail -3 /tmp/lab/logs/bridge-auth | cut -c1-210; tail -2 /tmp/lab/logs/sched; tail -3 /tmp/lab/logs/jqmod | cut -c1-155; df -h /tmp