echo 66 > /tmp/lab/author-cap
date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections,json,pathlib
R=pathlib.Path('.');z=collections.defaultdict(collections.Counter)
for (nm,h),l in sample.stats().items():z[json.loads((R/'work'/(nm+'.info')).read_text())['fam']].update(b for _,b in l)
print(dict(z));print('raw cand adm qa fuzz out',*[len(list(p.iterdir())) for p in [R/'raw',R/'cand',R/'adm',R/'qa',R/'probe',pathlib.Path('/app/output/tasks')]])
print('fuzz bad',[(p.stem,json.loads(p.read_text())['issues'][0][:95]) for p in (R/'probe').glob('*.json') if not json.loads(p.read_text())['ok']][:3])
PY
head -5 /tmp/lab/logs/psauth; tail -2 /tmp/lab/logs/admit