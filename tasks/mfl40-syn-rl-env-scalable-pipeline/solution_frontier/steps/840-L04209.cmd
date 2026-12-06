cat > freeze_votes.py <<'PY'
"""Atomic readout of completed Harbor result metadata at a stated cutoff. Does not change a runner or result file."""
from pathlib import Path
import json,time,hashlib
from pack import R
from sample import read
D=Path('/var/log/rsi/research')
def snap():
 start=time.time();rows=[]
 for f in sorted((R/'studies').glob('s*/key.json')):
  b=f.parent.name
  for n,v in read(f).items():
   for k in v.get('seeds',range(1,v['k']+1)):
    p=f.parent/'out/run'/f'{n}--seed-{k}'/'result.json'
    raw=p.read_bytes() if p.exists() and p.stat().st_mtime<=start else b''
    try:j=json.loads(raw)
    except ValueError:j={}
    ca=j.get('category','open');ex=j.get('agent_exit');missing=(R/'runner-health'/(b+'.json')).is_file()
    state='S' if ca=='resolved' else 'F' if ca=='unresolved' and (ex in ('Submitted','LimitsExceeded') or ex=='RepeatedFormatError' and j.get('format_error_at_token_cap')) else ('U' if missing else 'O') if ca=='open' else 'U'
    rows.append(dict(batch=b,task=n,sha256=v['hash'],seed=k,state=state,result_file_sha256=hashlib.sha256(raw).hexdigest() if raw else None,category=ca,agent_exit=ex,at_token_cap=j.get('format_error_at_token_cap'),agent_seconds=j.get('timings',{}).get('agent_seconds'),missing_controller=missing))
 tmp=R/'REPORT-CUTOFF.tmp';tmp.write_text(json.dumps(dict(epoch=start,utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime(start)),rows=rows)));tmp.replace(R/'REPORT-CUTOFF.json')
 out=D/'rollout-cutoff.jsonl';out.write_text(''.join(json.dumps(v)+'\n' for v in rows))
 from collections import Counter
 print('cutoff',time.strftime('%H:%M:%S UTC',time.gmtime(start)),len(rows),Counter(x['state'] for x in rows))
if __name__=='__main__':snap()
PY
python3 - <<'PY'
from pathlib import Path
p=Path('sample.py');s=p.read_text().replace('def stats():\n results={}', '''def stats():
 results={}
 cutoff=R/'REPORT-CUTOFF.json'
 if cutoff.is_file() and (R/'FREEZE_COMPLETE').is_file():
  for q in read(cutoff).get('rows',[]):results.setdefault((q['task'],q['sha256']),[]).append((q['seed'],q['state']))
  return results''');p.write_text(s)
p=Path('evidence_ledger.py');s=p.read_text().replace('now=time.time();date=',"snap=read(R/'REPORT-CUTOFF.json');snapmap={(a['batch'],a['task'],a['seed']):a for a in snap.get('rows',[])};now=snap.get('epoch') or time.time();date=")
s=s.replace("if ca=='open' and state=='U':", """rec=snapmap.get((key.parent.name,n,k))
    if rec:ca=rec['category'];end=rec['agent_exit'] or '';state=rec['state'];j={'timings':{'agent_seconds':rec['agent_seconds']}}
    if ca=='open' and state=='U':""")
p.write_text(s)
p=Path('report_write.py');s=p.read_text().replace("depth=read(LOG/'trajectory-depths.json');","""cutoff=read(R/'REPORT-CUTOFF.json')
 if cutoff:timestamp+=f" Rollout cutoff: {cutoff['utc']} ([outcome metadata and original result-file hashes](rollout-cutoff.jsonl))."
 depth=read(LOG/'trajectory-depths.json');""");p.write_text(s)
PY
python3 -m py_compile freeze_votes.py sample.py evidence_ledger.py report_write.py
ls /var/log/rsi/research/frozen-copy-repeat.json