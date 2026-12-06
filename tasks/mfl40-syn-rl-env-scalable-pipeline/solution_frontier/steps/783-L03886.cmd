python3 - <<'PY'
import json,pathlib
R=pathlib.Path('/tmp/lab');sel={p.name for p in pathlib.Path('/app/output/tasks').iterdir()};
for d in ['near','near2','nearq']:
 vals=[json.loads(p.read_text()) for p in (R/d).glob('*.json')]; print(d, len(vals));print([ (q['a'],q['b']) for q in vals if q.get('same')][:10])
PY