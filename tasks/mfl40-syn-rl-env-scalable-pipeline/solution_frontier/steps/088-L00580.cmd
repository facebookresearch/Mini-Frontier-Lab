date -u; tail -2 /tmp/lab/logs/manual; cat /tmp/lab/logs/pack | rg 'packed' | tail -5; cd /tmp/lab && python3 - <<'PY'
import sample,collections,pathlib
a=sample.stats();print(collections.Counter(b for l in a.values() for _,b in l));print(len(list(pathlib.Path('studies').iterdir())),len(list(pathlib.Path('/app/output/tasks').iterdir())))
PY