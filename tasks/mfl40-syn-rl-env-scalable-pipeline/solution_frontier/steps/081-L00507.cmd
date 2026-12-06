cd /tmp/lab && python3 - <<'PY'
import pathlib,json,collections
r=pathlib.Path('.');zz=[]
for p in (r/'studies').glob('*/out/run/*/result.json'):
 j=json.loads(p.read_text());nm=p.parent.name.split('--seed')[0];f=json.loads((r/'work'/(nm+'.info')).read_text())['fam']
 if f in ('inv','fast'):zz.append((nm,f,j.get('category'),j.get('steps'),j.get('agent_exit'),p))
print([(x[:5]) for x in zz[:10]])
if zz:
 p=zz[0][-1].with_name('trajectory.json');t=json.loads(p.read_text());print(str(type(t)),list(t)[:6] if isinstance(t,dict) else len(t))
 if isinstance(t,dict):
  print(str(t.get('messages',[])[:1])[:250]);print(str(t.get('messages',[])[-3:])[-450:])
PY
ls /tmp/lab/cand | wc -l; ls /tmp/lab/cand | rg '^ps|label|contone' | head; tail -4 /tmp/lab/logs/manual; cat /tmp/lab/err/ligature-glyph-advance-shape-match.txt | tail -5; date -u