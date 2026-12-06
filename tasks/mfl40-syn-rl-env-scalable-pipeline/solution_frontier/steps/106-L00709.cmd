date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections,json,pathlib
z=collections.defaultdict(collections.Counter)
for (n,h),l in sample.stats().items():
 f=json.loads((pathlib.Path('work')/(n+'.info')).read_text())['fam'];z[f].update(v for _,v in l)
print({k:[v['S'],v['F'],v['O']] for k,v in z.items()});print('outputs',len(list(pathlib.Path('/app/output/tasks').iterdir())))
PY
tail -2 /tmp/lab/logs/jqmod; tail -2 /tmp/lab/logs/psmod; head -3 /tmp/lab/logs/confirm | cut -c1-185; wc -l /tmp/lab/logs/manual