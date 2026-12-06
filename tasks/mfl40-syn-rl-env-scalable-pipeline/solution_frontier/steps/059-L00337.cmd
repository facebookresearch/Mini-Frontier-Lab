date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections,json,pathlib
R=pathlib.Path('.');z=collections.defaultdict(collections.Counter)
for (nm,h),l in sample.stats().items():z[json.loads((R/'work'/(nm+'.info')).read_text())['fam']].update(b for _,b in l)
print(dict(z));print('raw cand adm qa out',*[len(list(p.iterdir())) for p in [R/'raw',R/'cand',R/'adm',R/'qa',pathlib.Path('/app/output/tasks')]])
print('qa issues:',[(p.stem,json.loads(p.read_text())['issues'][0][:126]) for p in (R/'qa').glob('*.json') if not json.loads(p.read_text())['ok'] and json.loads(p.read_text())['issues']][:6])
PY
tail -n 3 /tmp/lab/logs/pack | cut -c1-220; tail -n 2 /tmp/lab/logs/psauth; tail -n 2 /tmp/lab/logs/extraauth