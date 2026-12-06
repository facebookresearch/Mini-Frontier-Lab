cd /tmp/lab && python3 - <<'PY'
import sample,collections,pathlib,json
r=pathlib.Path('.');stats=sample.stats();print(collections.Counter(b for l in stats.values() for _,b in l));print([(n,l) for (n,h),l in stats.items() if any(b=='F' for a,b in l)][:12])
for n in ['raw','cand','qa','adm','err','extra']:print(n,len(list((r/n).glob('*'))))
print([ (x.stem, json.loads(x.read_text())['issues']) for x in (r/'qa').glob('*.json') if not json.loads(x.read_text())['ok']][:3])
PY
date -u