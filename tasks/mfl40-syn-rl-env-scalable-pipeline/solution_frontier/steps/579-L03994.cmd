cat >admission_watch.py <<'PY'
"""Recover official receipts after controller exit and run the standard batch-admission wrapper under a supervisor."""
from pathlib import Path
import os,sys,json,time,subprocess,traceback
from pack import R,write,dg
from sample import read
def recover():
 picked=0
 for report in sorted((R/'checks').glob('*/check_results/*/task.json'),key=lambda x:x.stat().st_mtime):
  n=report.parent.name;p=R/'cand'/n;j=read(report);h=j.get('task_sha256');st=read(R/'stats'/(n+'.json'));dest=R/'adm'/(n+'.json')
  if not h or not p.exists() or h!=st.get('hash') or read(dest).get('hash')==h or dg(p)!=h:continue
  form=report.parents[1]/'format.jsonl'
  if not form.is_file():continue
  ff={x['task']:x['errors'] for x in map(json.loads,form.read_text().splitlines())}
  if n not in ff:continue
  good=bool(not ff[n] and j.get('admitted') and not j.get('probe_pass') and j.get('oracle')==[1,1] and j.get('nop')==[0,0] and j.get('regrade')==[1] and j.get('probes',{}).get('touch')==0)
  write(dest,json.dumps(dict(hash=h,ok=good,oracle=j.get('oracle'),nop=j.get('nop'),regrade=j.get('regrade'),touch=j.get('probes'),sec=j.get('seconds'),errors=j.get('errors'),batch=report.parents[2].name,recovered=True)));picked+=1
 print(time.strftime('%H:%M:%S'),'recovered actual matching official reports',picked,flush=True)
def main():
 while not (R/'ADM_STOP').exists():
  try:recover()
  except Exception as e:print('recovery',repr(e),flush=True)
  with (R/'logs'/('admission-worker-'+time.strftime('%H%M%S'))).open('w') as f:
   p=subprocess.Popen(['python3','-u','admit.py'],cwd=R,stdout=f,stderr=subprocess.STDOUT);print(time.strftime('%H:%M:%S'),'admission controller',p.pid,flush=True);p.wait();print('controller exit',p.returncode,flush=True)
  time.sleep(3)
if __name__=='__main__':main()
PY
python3 - <<'PY'
from pathlib import Path as P
p=P('admit.py');s=p.read_text().replace("for p in ds:shutil.copytree(p,st/'tasks'/p.name)","""for p in list(ds):
  try:shutil.copytree(p,st/'tasks'/p.name)
  except (FileNotFoundError,shutil.Error):
   shutil.rmtree(st/'tasks'/p.name,ignore_errors=True);ds.remove(p)
 if not ds:return""").replace("v=(p/'instruction.md').stat().st_mtime_ns","try:v=(p/'instruction.md').stat().st_mtime_ns\n     except FileNotFoundError:continue").replace("ds.sort(key=lambda x:(x.stat().st_mtime,x.name))","""def priority(x):
     try:fam=json.loads((R/'stats'/(x.name+'.json')).read_text()).get('fam','')
     except:fam=''
     return (-int(fam in ('repo','fieldbook','coupled','campaign-long')),x.stat().st_mtime if x.exists() else 0,x.name)
    ds.sort(key=priority)""");p.write_text(s)
print('wrote admission worker protection')
PY
python3 -m py_compile admit.py admission_watch.py
python3 -u admission_watch.py >logs/admission-supervisor 2>&1