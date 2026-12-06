date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections,pathlib,json
z=collections.defaultdict(collections.Counter)
for (n,h),l in sample.stats().items():z[json.loads((pathlib.Path('work')/(n+'.info')).read_text())['fam']].update(b for _,b in l)
print({k:[v['S'],v['F'],v['O']] for k,v in z.items()});print('packed/published',len(list(pathlib.Path('cand').iterdir())),len(list(pathlib.Path('/app/output/tasks').iterdir())),'official checks',len(list(pathlib.Path('adm').iterdir())))
PY
tail -4 /tmp/lab/logs/confirm | cut -c1-200; tail -3 /tmp/lab/logs/bridge-pack | cut -c1-155; tail -2 /tmp/lab/logs/synth-auth | cut -c1-110; tail -4 /tmp/lab/logs/portfix | cut -c1-140