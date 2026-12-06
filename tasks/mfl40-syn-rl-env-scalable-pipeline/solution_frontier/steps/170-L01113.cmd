python3 - <<'PY'
from pathlib import Path
import json
P=Path('/tmp/lab')
p=P/'pack.py';s=p.read_text().replace("seen[p.name]=p.stat().st_mtime_ns;ex.submit(action,p)", "seen[p.name]=p.stat().st_mtime_ns\n    try:fam=json.loads((R/'work'/(p.stem+'.info')).read_text())['fam']\n    except Exception:continue\n    if fam in ('synth','releng','diagnose','qualification'):continue\n    ex.submit(action,p)");p.write_text(s)
p=P/'repair.py';s=p.read_text().replace("p=R/'raw'/(slug+'.txt');ep=", "if fam not in ('sql','inv','opt','fast','codec','rpc','compile','xslt'):return\n p=R/'raw'/(slug+'.txt');ep=");p.write_text(s)
p=P/'adjudicate.py';s=p.read_text().replace("j.update(hash=h,reviewer=", "j['raw_ok']=j.get('ok');j['ok']=j.get('kind')=='none' and not any(str(e).strip() for e in j.get('issues',[]))\n  j.update(hash=h,reviewer=");s=s.replace('Return ONLY JSON {"ok"', 'When you confirm a defect, ok MUST be false, with nonempty issues and kind other than none. When you overturn the auditor, ok MUST be true, with empty issues and kind none. Return ONLY JSON {"ok"');p.write_text(s)
for f in (P/'confirm').glob('*.json'):
 j=json.loads(f.read_text());j['raw_ok']=j.get('raw_ok',j['ok']);j['ok']=j.get('kind')=='none' and not any(str(e).strip() for e in j.get('issues',[]));f.write_text(json.dumps(j))
p=P/'scheduler.json';j=json.loads(p.read_text());j['prior'].update(synth=13,qualification=12,releng=11,diagnose=12,bridge=13,manual=11);j['pair']=['manual','sqlvm','rpc','jq','ps','bridge','synth','compile','qualification','releng','diagnose'];p.write_text(json.dumps(j))
(P/'author-cap').write_text('0\n')
p=P/'blind.py';s=p.read_text().replace("'bridge':'/work/convert.py'","'bridge':'/work/convert.py','synth':'/work/recover.py'");p.write_text(s)
PY
python3 -m py_compile pack.py repair.py adjudicate.py blind.py
true
