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
