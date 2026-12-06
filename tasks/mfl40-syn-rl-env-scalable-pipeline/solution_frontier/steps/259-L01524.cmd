python3 - <<'PY'
import json,glob
p=glob.glob('studies/*/out/run/*/trajectory.json')[0];j=json.load(open(p));print(p,j.keys());print(str(j.get('info',{}))[:2600]);print('sample tool', [(m.get('role'),list(m.keys())) for m in j['messages'][:6]])
PY
rg -n 'container_name|container_id|docker |environment|docker exec' /app/harness/harness_ext/substrate_backend.py | head -60