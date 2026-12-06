cd /tmp/lab && python3 - <<'PY'
import pathlib,json
fs=list(pathlib.Path('studies').glob('*/out/run/*/trajectory.json'))
for p in [x for x in fs if any(q in str(x) for q in ['camera-rig-session','router-coinvariant','sparse-matrix-format','subscription-entitlement'])][:4]:
 t=json.loads(p.read_text());print(p.parent.name)
 for m in t.get('messages',[]):
  if m.get('role')=='assistant':
   calls=m.get('tool_calls',[]) or m.get('extra',{}).get('actions',[]);s=str(calls)
   if s!='[]':print(s[:140].replace('\n',' '))
PY