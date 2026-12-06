cd /tmp/lab && python3 - <<'PY'
import json,collections,statistics as S,pathlib
r=pathlib.Path('.')
for fam in ['inv','sql','fast','codec','ps','xslt','opt']:
 a=[(p.stem,j) for p in (r/'work').glob('*.info') if (j:=json.loads(p.read_text()))['fam']==fam]
 if a:print(fam,len(a),sum((r/'cand'/n).exists() for n,j in a),int(S.median(j['usage']['completion_tokens'] for n,j in a)),a[-1][-1]['usage'].get('completion_tokens_details',{}))
print([(p.name, json.loads(p.read_text())['issues']) for p in (r/'probe').glob('*') if not json.loads(p.read_text())['ok']][:3])
PY
ls /tmp/lab/extra | rg 'contour' | head -4; tail -1 /tmp/lab/logs/sample