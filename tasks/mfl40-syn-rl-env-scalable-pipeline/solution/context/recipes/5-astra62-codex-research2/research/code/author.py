import random,time,re,sys,argparse,json,traceback,os,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from api import chat
R=Path('/tmp/lab'); old=Path('/app/context/recipes/2-astra62-codex/forge'); src=Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge')
deny=re.compile(r'\b(?:rowhammer|spectre|meltdown|phishing|side[- ]channel|privilege[- ]escalation|buffer[- ]overflow[- ]exploit|firearm|artillery|warhead|bioweapon|weapon|malware|attack|shellcode|exploit|evasion|nuclear|gene|genomic|virus|pathogen|viruses|dna|rna|biological|ballistic|weaponry|munition|intrusion|ransomware|stealth|battlefield|missile)s?\b',re.I)
def queue():
 rows=[]
 for fn,fam in [('briefsql','sql'),('briefplan','inv'),('witness-briefs','inv'),('scale-briefs','fast'),('briefperf','fast'),('briefsource','codec')]:
  for line in (old/fn).read_text().splitlines():
   if '|' in line:
    x=line.split('|');rows.append((fam,x[0],x[-1]))
 for p in sorted((R/'ideas').glob('*.json')):
  try:rows.extend(json.loads(p.read_text()))
  except Exception:pass
 return rows
def build(item,engine='d',budget=3300):
 fam,slug,idea=item;p=R/'raw'/(slug+'.txt')
 if p.exists():return
 base=(R/'prompts/base').read_text();prompt=(R/'prompts'/fam).read_text()
 try:
  a=time.time();body,reason,usage,think=chat([dict(role='system',content=base+'\n'+prompt),dict(role='user',content=f'Task: {slug}. Technical brief: {idea}\nDevelop its core mechanism into a rigorous and substantial task. All code and functions must work together as stated.')],engine,15600,.65,True,budget=budget)
  if reason!='stop' or len(body)<1500:raise ValueError(f'{reason} {len(body)}')
  (R/'work'/(slug+'.info')).write_text(json.dumps(dict(fam=fam,slug=slug,idea=idea,seconds=time.time()-a,usage=usage)))
  t=p.with_suffix('.writing');t.write_text(body);t.replace(p)
  print(time.strftime('%H:%M:%S'),fam,slug,usage.get('completion_tokens'),round(time.time()-a),flush=True)
 except Exception as e:print('ERROR',slug,type(e).__name__,str(e)[:400],flush=True)
def main():
 import threading
 ap=argparse.ArgumentParser();ap.add_argument('-j',type=int,default=110);ap.add_argument('--seed',type=int,default=2020);ap.add_argument('--limit',type=int,default=1200);ap.add_argument('--fams',default='sql,fast,inv,codec');ap.add_argument('--budget',type=int,default=3300);ap.add_argument('--engine',default='d');a=ap.parse_args();rng=random.Random(a.seed);seen=set()
 with ThreadPoolExecutor(a.j) as ex:
  futures=set()
  while len(seen)<a.limit or futures:
   futures={f for f in futures if not f.done()}
   if (R/'AUTHOR_STOP').exists():break
   cap=int((R/'author-cap').read_text()) if (R/'author-cap').exists() else a.j
   if len(futures)<min(a.j,cap) and len(seen)<a.limit:
    opts=[x for x in queue() if x[0] in a.fams.split(',') and x[1] not in seen and re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',x[1]) and not deny.search(x[1]+" "+x[-1]) and not (R/'raw'/(x[1]+'.txt')).exists()];rng.shuffle(opts)
    done=set()
    for x in opts:
     if x[1] in seen:continue
     seen.add(x[1]);futures.add(ex.submit(build,x,a.engine,a.budget))
     if len(futures)>=min(cap,a.j) or len(seen)>=a.limit:break
   time.sleep(2)
if __name__=='__main__':main()
