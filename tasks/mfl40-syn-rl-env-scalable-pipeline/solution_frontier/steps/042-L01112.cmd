cat > /tmp/lab/repair.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,time,json,sys,re,random,traceback
from api import chat
from pack import sections,R
def repair(slug,cnt):
 info=json.loads((R/'work'/f'{slug}.info').read_text());fam=info['fam']
 p=R/'raw'/(slug+'.txt');ep=R/'err'/(slug+'.txt')
 if not p.exists() or not ep.exists() or (R/'cand'/slug).exists():return
 raw=p.read_text();err=ep.read_text()
 sections0=sections(raw);need=['OVERVIEW']+(['SCHEMA'] if fam=='sql' else [])+['CONTRACT','PROGRAM','PROFILE']
 if len(sections0)<2:
  msg='An initial draft did not follow the section protocol. Write a full new task from the brief, including every required section.'
  ctx=''
 else:
  msg='Fix this draft: its real compile or differential replay reported the error below. Keep the difficult core and public semantics wherever correct. Fix the root cause across seed profiles, rather than coding around the failing seed. Do not relax correctness. Output all sections you change, with exact markers. Omit unchanged sections; include any missing sections. No text outside sections, no markdown fences.'
  ctx='\nDRAFT:\n'+raw[:80000]+'\nERROR ON REAL HARNESS/CAPTURE:\n'+err[-4100:]
 prompt=(R/'prompts/base').read_text()+'\n'+(R/'prompts'/fam).read_text()
 try:
  s,reason,usage,_=chat([dict(role='system',content=prompt),dict(role='user',content=info['idea']+'\n'+msg+ctx)],'d',14700,.4,True,budget=4400)
  chans=sections(s);assert reason=='stop' and chans.keys() & set(need), 'missing replacement'
  cur=sections0.copy();cur.update(chans);assert set(need)<=set(cur),'missing required section'
  nr='\n'.join('=== '+k+' ===\n'+cur[k].strip()+'\n' for k in need)
  hist=R/'repair'/slug;hist.mkdir(exist_ok=True);(hist/f'{cnt}-before').write_text(raw);(hist/f'{cnt}-error').write_text(err)
  tmp=p.with_suffix('.rewrite');tmp.write_text(nr);tmp.replace(p)
  print(time.strftime('%H:%M:%S'),slug,'repaired',list(chans),flush=True)
 except Exception as e:print('repair exception',slug,str(e)[:300],flush=True)
def main():
 seen={};count={};fut={};rng=random.Random(981)
 with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 48) as ex:
  while not (R/'REPAIR_STOP').exists():
   fut={k:v for k,v in fut.items() if not v.done()};opts=[]
   for e in (R/'err').glob('*.txt'):
    k=e.stem
    if k in fut or (R/'cand'/k).exists() or e.stat().st_mtime_ns==seen.get(k) or count.get(k,0)>=2:continue
    if time.time()-e.stat().st_mtime<3:continue
    opts.append((rng.random(),k,e.stat().st_mtime_ns))
   opts.sort()
   for _,k,mt in opts[:max(0,ex._max_workers-len(fut))]:
    seen[k]=mt;count[k]=count.get(k,0)+1;fut[k]=ex.submit(repair,k,count[k])
   time.sleep(2)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u repair.py 47 > logs/repair 2>&1