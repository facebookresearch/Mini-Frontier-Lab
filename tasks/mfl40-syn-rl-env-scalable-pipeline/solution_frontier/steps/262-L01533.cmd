sed -n '70,145p' /app/harness/harness_ext/substrate_backend.py; sed -n '250,321p' /app/harness/shared_harness/runner.py; python3 - <<'PY'
import glob,json
p=glob.glob('studies/*/out/run/*/trajectory.json')[0];j=json.load(open(p));print(j['info']['config']['environment']);print(j['info'].keys());m=next(m for m in j['messages'] if m.get('tool_calls'));print(m['tool_calls'][0].keys(),str(m['tool_calls'][0])[:390])
PY