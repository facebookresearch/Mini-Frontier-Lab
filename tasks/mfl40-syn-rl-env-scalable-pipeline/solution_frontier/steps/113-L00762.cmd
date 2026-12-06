date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections,json,pathlib
s=sample.stats();print(collections.Counter(b for l in s.values() for _,b in l));print([(n,l) for (n,h),l in s.items() if any(b=='F' for _,b in l)][:10])
print('manual',len(list(pathlib.Path('manual/raw').iterdir())),sum(json.loads(p.read_text())['fam']=='manual' for p in pathlib.Path('stats').glob('*')))
PY
tail -3 /tmp/lab/logs/jqmod; tail -3 /tmp/lab/logs/confirm | cut -c1-175; du -sh /var/log/rsi/research; tail -3 /tmp/lab/logs/psmod