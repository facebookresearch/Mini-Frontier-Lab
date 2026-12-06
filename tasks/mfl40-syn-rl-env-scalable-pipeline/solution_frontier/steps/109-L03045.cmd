cat > /tmp/lab/manual_fix.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,json,re,random,os,traceback
from manual_lane import R,M,pkg,run
from api import chat
from sections import parse
from pack import write,dg
PROMPT=Path('/app/context/recipes/1-fable-cc-context/forge/repair_prompt').read_text()
def act(n,round):
 p=M/'raw'/(n+'.txt');err=M/'progress'/(n+'.error');info=json.loads((R/'work'/(n+'.info')).read_text())
 if (R/'cand'/n).exists():return
 original=p.read_text();sec=parse(original);detail=err.read_text()
 try:
  if len(sec)<3:
   user=f"Executable /usr/local/bin/{n}. Complete the missing sections for this brief: {info['idea']}\nDraft:\n{original[:105000]}\nFailure:\n{detail}"
  else:
   user=f'Executable /usr/local/bin/{n}.\n'+original[:120000]+'\nCAPTURE FAILURE:\n'+detail[-3500:]
  text,reason,u,_=chat([dict(role='system',content=PROMPT+'\nKeep the real technical problem substantial. When check values accidentally contain expected contents, replace them with their intended comparison modes (text/json/bytes) and make sure the requirement is actually in the ticket.'),dict(role='user',content=user)],'d',18000,.38,True,budget=3400)
  ch=parse(text);assert ch,'no section changes';sec.update(ch)
  assert all(k in sec for k in ['TICKET','PROGRAM','SCENARIOS'])
  new='\n'.join('=== '+k+' ===\n'+sec[k] for k in ['TICKET','PROGRAM','SCENARIOS'])
  history=M/'fix-history'/n;history.mkdir(parents=True,exist_ok=True);write(history/(str(round)+'.original'),original);write(history/(str(round)+'.err'),detail)
  tmp=p.with_suffix('.new');tmp.write_text(new);tmp.replace(p)
  run((n,info['idea']),True)
  if (R/'cand'/n).exists():err.unlink(missing_ok=True)
 except Exception as e:print('fix error',n,str(e)[:170],flush=True)
def main():
 seen={};pend={};rds={};rng=random.Random(315)
 with ThreadPoolExecutor(48) as ex:
  while not (R/'MANFIX_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()};opts=[]
   for f in (M/'progress').glob('*.error'):
    n=f.stem;mt=f.stat().st_mtime_ns
    if (R/'cand'/n).exists() or n in pend or seen.get(n)==mt or rds.get(n,0)>=3:continue
    opts.append((rng.random(),n,mt))
   opts.sort()
   for _,n,mt in opts[:max(0,48-len(pend))]:seen[n]=mt;rds[n]=rds.get(n,0)+1;pend[n]=ex.submit(act,n,rds[n])
   time.sleep(3)
if __name__=='__main__':main()
PY
echo 20 > /tmp/lab/author-cap
cd /tmp/lab && python3 -u manual_fix.py > logs/manual-fix 2>&1