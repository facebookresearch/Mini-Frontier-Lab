from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,os,sys,random,subprocess,tempfile,shutil,hashlib,traceback
from pack import R,write
from sample import read
from api import chat
from modwrite import code
from author import deny
D=R/'field-repair';D.mkdir(exist_ok=True)
def salvage(w,stamp):
 n=w.name;q=D/n;q.mkdir(exist_ok=True)
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);o=t/'out';o.mkdir();cid='field-'+os.urandom(5).hex()
   cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1','--memory','1g','--pids-limit','96','--read-only','--tmpfs','/tmp:rw,exec,size=180m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONHASHSEED=0','-e','FIELD_TOOL='+n,'-v',str(w/'program.py')+':/usr/local/bin/'+n+':ro','-v',str(w/'cases.py')+':/cases/cases.py:ro','-v',str(o)+':/out:rw','-v',str(R/'record_fields.py')+':/records.py:ro','python:3.12-slim-bookworm','python3','-B','/records.py']
   try:r=subprocess.run(cmd,capture_output=True,timeout=135)
   except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);raise ValueError('case extraction exceeded cap')
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-700:])
   if (w/'cases.py').stat().st_mtime_ns!=stamp or (R/'legacy_parents'/n).exists() or (R/'cand'/n).is_dir():return
   orig=(w/'cases.py').read_bytes();new=(o/'cases.py').read_bytes();assert orig!=new
   h=hashlib.sha256(orig).hexdigest();(q/(h+'.before')).write_bytes(orig);v=read(o/'metric.json');write(q/'metric.json',json.dumps(v))
   f=w/'cases.updated';f.write_bytes(new);f.replace(w/'cases.py');print(time.strftime('%H:%M:%S'),'field record recovery',n,v,flush=True)
 except Exception as e:write(q/'error',str(e)[-900:]);print('no valid crop',n,str(e).replace('\n',' ')[-160:],flush=True)
def fix(w):
 n=w.name;q=D/n;orig=(w/'cases.py').read_text();prog=(w/'program.py').read_text()
 try:
  prompt=(R/'prompts/archive-cases').read_text()+'\nThe supplied earlier corpus failed actual unprivileged execution. Repair the root causes, using the real program below. Make all args exclude the executable name. Return working Python cases() source only. No imports from the application, no filesystem or process operations in the generator. It may construct valid binary inputs in memory. Start with two small valid but meaningful cases (under 18KB each), then varied substantive interactions. Include at least 14 different successful workflows and some meaningful boundary behavior. Do not include golden results.'
  msg='Actual application:\n'+prog+'\nEarlier fixture module:\n'+orig[:28000]+'\nObserved capture problem:\n'+(q/'error').read_text()+'\nMore evidence:\n'+(w/'error').read_text()[-1200:]
  s,*_=chat([dict(role='system',content=prompt),dict(role='user',content=msg)],'d',10600,.36,False);c=code(s,'cases');assert c and len(c)>1200
  if (R/'legacy_parents'/n).is_dir() or (R/'cand'/n).is_dir() or (w/'cases.py').read_text()!=orig:return
  write(q/'older-fixtures.py',orig);write(w/'cases.casefix',c);(w/'cases.casefix').replace(w/'cases.py');print(time.strftime('%H:%M:%S'),'field author repaired',n,flush=True)
 except Exception as e:print('field author inconclusive',n,str(e)[:100],flush=True)
def main():
 handled=set();written=set();pd={};au={};rng=random.Random(4713)
 with ThreadPoolExecutor(7) as dx,ThreadPoolExecutor(20) as ax:
  while not (R/'FIELDREPAIR_STOP').exists():
   pd={k:f for k,f in pd.items() if not f.done()};au={k:f for k,f in au.items() if not f.done()};ops=[];fixes=[]
   for f in (R/'legacy_write').glob('*/error'):
    w=f.parent;n=w.name;q=D/n
    if not (w/'cases.py').is_file() or (R/'legacy_parents'/n).is_dir() or (R/'cand'/n).is_dir() or deny.search(n) or n in pd or n in au or (q/'metric.json').is_file():continue
    mt=(w/'cases.py').stat().st_mtime_ns;tag=n,mt
    if tag not in handled:ops.append((rng.random(),w,mt))
    elif n not in written and (q/'error').is_file():fixes.append((rng.random(),w))
   for _,w,mt in sorted(ops)[:max(0,7-len(pd))]:handled.add((w.name,mt));pd[w.name]=dx.submit(salvage,w,mt)
   for _,w in sorted(fixes)[:max(0,20-len(au))]:written.add(w.name);au[w.name]=ax.submit(fix,w)
   time.sleep(5)
if __name__=='__main__':main()
