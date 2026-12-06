from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import author,time,random,sys,json,re,os
from api import chat
R=author.R
def build(x):
 fam,slug,idea=x;p=R/'raw'/(slug+'.txt')
 if p.exists():return
 try:
  t=time.time();s,reason,u,_=chat([dict(role='system',content=(R/'prompts'/fam).read_text()),dict(role='user',content=f'Original brief for {slug}: {idea}\nFill every requested section, with the stated call signatures. Design for an offline software engineer. Avoid unsupported dependencies. Do not include model deliberation in the answer.')],'d',16000,.66,True,budget=4400)
  if reason!='stop' or len(s)<1400:raise ValueError((reason,len(s)))
  (R/'work'/(slug+'.info')).write_text(json.dumps(dict(fam=fam,slug=slug,idea=idea,seconds=time.time()-t,usage=u)))
  tmp=p.with_suffix('.extra');tmp.write_text(s);tmp.replace(p)
  print(time.strftime('%H:%M:%S'),fam,slug,u.get('completion_tokens'),flush=True)
 except Exception as e:print('error',slug,str(e)[:350],flush=True)
def main():
 fams=sys.argv[1].split(',');workers=int(sys.argv[2]);seen=set();rng=random.Random(813);futs=set()
 with ThreadPoolExecutor(workers) as ex:
  while not (R/'EXTRA_STOP').exists():
   futs={f for f in futs if not f.done()};allr=[]
   for p in (R/'extra').glob('*.json'):
    try:allr.extend(json.loads(p.read_text()))
    except:pass
   rng.shuffle(allr)
   for x in allr:
    if len(futs)>=workers:break
    if x[0] not in fams or x[1] in seen or (R/'work'/(x[1]+'.info')).exists() or not re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',x[1]) or author.deny.search(' '.join(x)):continue
    if not (R/'prompts'/x[0]).exists():continue
    seen.add(x[1]);futs.add(ex.submit(build,x))
   time.sleep(2)
if __name__=='__main__':main()
