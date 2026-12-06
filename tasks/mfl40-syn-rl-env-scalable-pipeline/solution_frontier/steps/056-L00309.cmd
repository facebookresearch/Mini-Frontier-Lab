date -u; tail -2 /tmp/lab/logs/{buildmath,buildps} 2>/dev/null || true; ls /tmp/lab/extra | wc -l; cat /tmp/lab/logs/buildmath | tail -4; cat /tmp/lab/logs/buildps | tail -6; cd /tmp/lab && python3 - <<'PY'
import sample,collections,json,pathlib
s=sample.stats();print(collections.Counter(b for l in s.values() for _,b in l));print(collections.Counter(json.loads(p.read_text())['fam'] for p in pathlib.Path('stats').glob('*.json')));print('ad/qa/out',len(list(pathlib.Path('adm').iterdir())),len(list(pathlib.Path('qa').iterdir())),len(list(pathlib.Path('/app/output/tasks').iterdir())))
PY