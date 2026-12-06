"""Run unmodified reference payloads on other domain cores; do not mistake a reusable implementation for 100 unique mechanisms."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json,os,time,random,subprocess,hashlib
from pack import R,write,dg
from sample import read
from select_rules import geth
D=R/'transfer';D.mkdir(exist_ok=True)
def run(a,b,st,group):
 n=a.name;m=b.name;cid='xfer-'+os.urandom(5).hex();img='rsi-task-'+dg(b/'environment')[:24]+':v1';k=D/(n+'--'+m+'.json')
 try:
  cmd=['docker','run','--rm','--name',cid,'--network','none','--cpus','1','--memory','1800m','--pids-limit','96','-v',str(a/'solution')+':/solution:ro','-v',str(b/'tests')+':/tests:ro','-e','PYTHONDONTWRITEBYTECODE=1',img,'bash','-c','set -eu\nmkdir -p /logs/verifier\nbash /solution/solve.sh > /tmp/install.out 2>&1\nbash /tests/test.sh > /tmp/grade.out 2>&1 || true\ncat /logs/verifier/reward.txt']
  r=subprocess.run(cmd,capture_output=True,timeout=140)
  assert r.returncode==0 and r.stdout.strip() in (b'0',b'1'),(r.returncode,r.stderr[-220:])
  out=dict(donor=n,recipient=m,recipient_hash=st['hash'],donor_solution=dg(a/'solution'),group=group,passed=int(r.stdout.strip()),placed_without_edits=True)
  write(k,json.dumps(out));print(time.strftime('%H:%M:%S'),group,n,'=>',m,out['passed'],flush=True)
 except subprocess.TimeoutExpired:subprocess.run(['docker','rm','-f',cid],capture_output=True);write(k,json.dumps(dict(group=group,other='timeout')))
 except Exception as e:write(k,json.dumps(dict(group=group,other=str(e)[:280])))
def main():
 rng=random.Random(11623);groups=defaultdict(list);seen=set()
 for f in sorted((R/'stats').glob('*.json')):
  s=read(f);fam=s.get('fam');n=f.stem;p=R/'cand'/n
  if not p.is_dir() or not geth('adm',n,s.get('hash')).get('ok'):continue
  if fam in ('scan','synth','coupled') and s.get('c_source_solver'):g=fam+'/source-derived'
  elif fam in ('scan','synth'):g=fam+'/prior'
  elif fam in ('archive','sqlvm','ps','campaign-long'):g=fam
  else:continue
  c=(g,s.get('core',n))
  if c in seen:continue
  seen.add(c);groups[g].append((p,s))
 with ThreadPoolExecutor(6) as ex:
  fs=[]
  for g,arr in groups.items():
   rng.shuffle(arr)
   for (a,u),(b,v) in zip(arr[:6],arr[6:12]):
    if not (D/(a.name+'--'+b.name+'.json')).is_file():fs.append(ex.submit(run,a,b,v,g))
  for f in fs:f.result()
if __name__=='__main__':main()
