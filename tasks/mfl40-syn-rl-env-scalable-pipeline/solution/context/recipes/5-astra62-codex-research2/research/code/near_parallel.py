"""Screen nearest algorithmic neighbors with a second local reader, using behavior cards instead of filenames."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,random,hashlib,shutil
from routed_q import request as qwen
import near_mechanism as mod
from pack import R
from sample import read
def route(msg,engine,max_tokens,temp,thinking=False,**kw):
 return qwen(msg,max_tokens,temp,kw.get('json_mode',False),.74)
def main():
 mod.chat=route;md=R/'mechanisms-q';pairs=R/'nearq';md.mkdir(exist_ok=True);pairs.mkdir(exist_ok=True);mod.D=md;mod.N=pairs
 rng=random.Random(7762);seen=set();isp=set();a={};b={};last=0;neighbors=[]
 with ThreadPoolExecutor(10) as ax,ThreadPoolExecutor(8) as bx:
  while not (R/'MECHANISM_STOP').exists():
   a={k:v for k,v in a.items() if not v.done()};b={k:v for k,v in b.items() if not v.done()};cards={};options=[];cores=mod.pick()
   for c,(v,n,p,st) in cores.items():
    if st.get('fam')=='fieldbook':src=(p/'solution/portable.py').read_text()
    elif st.get('fam')=='campaign-long':src=(p/'environment/work/twin.c').read_text().split('word measurement(',1)[-1]
    else:
     try:src=mod.source(p,st)
     except:continue
    h=hashlib.sha256((c+'\0'+src).encode()).hexdigest()
    j=read(md/(h+'.json')) or read(R/'mechanisms'/(h+'.json'))
    if j.get('operation'):cards[c]=j
    elif h not in seen:options.append((v+rng.random(),n,p,st,c,h,src))
   options.sort(reverse=True)
   for j in range(0,min(len(options),3*(10-len(a))),3):
    gr=options[j:j+3];seen.update(x[5] for x in gr);a[gr[0][5]]=ax.submit(mod.request,gr)
   if time.time()-last>35:
    vv={c:(x['operation']+' '+x.get('keywords',''),x['distinctive']) for c,x in cards.items() if x.get('distinctive')};neighbors=mod.sim_pairs(vv) if vv else [];last=time.time();print(time.strftime('%H:%M:%S'),len(vv),'grounded mechanisms,',len(neighbors),'neighbor pairs',flush=True)
   os=[z for z in neighbors if z[1] in cards and z[2] in cards and (z[1],z[2]) not in isp and not (pairs/(mod.key(z[1],z[2])+'.json')).is_file()]
   for j in range(0,min(len(os),8*(8-len(b))),8):
    gr=os[j:j+8];isp.update((x,y) for _,x,y in gr);b[gr[0][1:]]=bx.submit(mod.compare,gr,cards.copy())
   time.sleep(6)
if __name__=='__main__':main()
