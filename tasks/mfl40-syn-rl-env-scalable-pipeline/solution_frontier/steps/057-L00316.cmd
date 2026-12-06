cd /tmp/lab && python3 - <<'PY'
import pathlib,collections,json,time,sample
z=collections.defaultdict(collections.Counter)
for (nm,h),l in sample.stats().items():
 f=json.loads((pathlib.Path('work')/(nm+'.info')).read_text())['fam']
 z[f].update(x[1] for x in l)
print(dict(z))
PY
ls /tmp/lab/studies/*/out/run/*--seed-1 | head -24; rg '^(?!#)' /dev/null --pcre2; tail -2 /tmp/lab/logs/extraauth; head -10 /tmp/lab/cand/camera-rig-session/environment/work/semantics.py