"""Distinguish missing result files from genuine live harness processes, without changing any harness artifact."""
from pathlib import Path
import time,json,os,re
from collections import Counter
from pack import R,write
from sample import read
D=R/'runner-health';D.mkdir(exist_ok=True)
def processes():
 a=set();b=set()
 for p in Path('/proc').glob('[0-9]*'):
  try:cmd=(p/'cmdline').read_bytes().decode().split('\0')
  except:continue
  if 'shared_harness.runner' in cmd and '--output' in cmd:
   try:a.add(Path(cmd[cmd.index('--output')+1]).parents[1].name)
   except:pass
  elif cmd and Path(cmd[0]).name=='bash' and any('sample' in Path(x).name and x.endswith('.sh') for x in cmd[1:4]):
   for k in cmd[1:]:
    m=re.match(r'/tmp/lab/studies/(s[0-9]+)/out/?$',k)
    if m:b.add(m[1])
 return a,b
def census():
 live,launch=processes();r=Counter();potential=[];now=time.time()
 for f in (R/'studies').glob('s*/key.json'):
  age=now-f.stat().st_mtime;g=f.parent.name;bad=False
  for n,info in read(f).items():
   for k in info.get('seeds',range(1,info['k']+1)):
    if (f.parent/'out/run'/f'{n}--seed-{k}'/'result.json').exists():continue
    if g in live:r['running']+=1
    elif g in launch or age<180:r['launching']+=1
    else:r['no_controller']+=1;bad=True
  if bad:potential.append(g)
 return r,set(potential)
def main():
 prev=set();times={}
 while not (R/'HEALTH_STOP').exists():
  v,b=census();now=time.time()
  for g in b:
   times.setdefault(g,now)
   if g in prev and now-times[g]>=18 and not (D/(g+'.json')).exists():
    write(D/(g+'.json'),json.dumps(dict(batch=g,first_seen=times[g],last_seen=now,why='no shared harness runner or launch shell on two process censuses, batch older than 3 minutes, at least one absent result')))
  for g in set(times)-b:times.pop(g,None)
  write(D/'current',json.dumps(dict(time=now,**v)));print(time.strftime('%H:%M:%S'),dict(v),flush=True);prev=b;time.sleep(20)
if __name__=='__main__':main()
