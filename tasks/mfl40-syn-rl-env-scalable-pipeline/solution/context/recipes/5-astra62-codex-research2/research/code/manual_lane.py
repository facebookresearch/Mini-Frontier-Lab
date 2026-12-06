from pathlib import Path
import json,random,sys,os,time,re,shutil,traceback
from concurrent.futures import ThreadPoolExecutor
from api import chat
from author import deny
from pack import R,dg
M=R/'manual';sys.path.insert(0,str(M))
import importlib.util
# Load separate prior recipe modules with their own ROOT.
import package as pkg
pkg.ROOT=M
OLD=Path('/app/context/recipes/2-astra62-codex/forge');OLD2=Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge')
def run(x,thinking):
 nm,idea=x;path=M/'raw'/(nm+'.txt')
 meta=R/'work'/(nm+'.info')
 if (R/'cand'/nm).exists() or meta.exists() and json.loads(meta.read_text()).get('fam')!='manual':return
 try:
  if not path.exists():
   t=time.time()
   raw,reason,u,_=chat([dict(role='system',content=(M/'cli_prompt_hard').read_text()),dict(role='user',content='Executable: /usr/local/bin/'+nm+'\nEngineering brief: '+idea)],'d',20000,.68,thinking,budget=4800)
   if reason!='stop' or len(raw)<1200:raise ValueError('incomplete')
   meta.write_text(json.dumps(dict(fam='manual',slug=nm,idea=idea,usage=u,thinking=thinking,seconds=time.time()-t)))
   path.write_text(raw)
  pkg.build(nm,data=path.read_text(),destination=R/'cand')
  output=R/'cand'/nm
  (R/'stats'/(nm+'.json')).write_text(json.dumps(dict(hash=dg(output),fam='manual',distinct=0)))
  print(time.strftime('%H:%M:%S'),'packed',nm,flush=True)
 except Exception as e:
  (M/'progress'/(nm+'.error')).write_text(traceback.format_exc()[-3500:])
  print('manual failed',nm,str(e)[-160:],flush=True)
def main():
 opts=[]
 for fn in ['brief1','brief2','briefrepo','briefops','briefdata','artifact-briefs','native-briefs']:
  for l in (OLD/fn).read_text().splitlines():
   if '|' not in l:continue
   k,*rest=l.split('|');v=rest[-1]
   if not deny.search(k+' '+v):opts.append((k,v))
 for l in (OLD2/'catalog').read_text().splitlines():
  if '|' not in l:continue
  x=l.split('|');k=x[0];v=x[-1]
  if not deny.search(k+' '+v):opts.append((k,v))
 rng=random.Random(121);rng.shuffle(opts);seen=set();clean=[]
 for k,v in opts:
  if k not in seen and re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',k):seen.add(k);clean.append((k,v))
 with ThreadPoolExecutor(58) as ex:
  fut=set();i=0
  while i<len(clean) and not (R/'MANUAL_STOP').exists():
   fut={f for f in fut if not f.done()}
   while i<len(clean) and len(fut)<58:
    x=clean[i];i+=1;fut.add(ex.submit(run,x,i%4!=0))
   time.sleep(2)
if __name__=='__main__':main()
