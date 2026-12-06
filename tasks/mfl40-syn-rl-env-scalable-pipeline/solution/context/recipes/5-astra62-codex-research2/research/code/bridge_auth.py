from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,re,json,random,sys,hashlib
from pack import R,sections,write
from modwrite import code
from sample import read
from api import chat
B=R/'bridge'
def author(p,st,side):
 nm=p.name;w=B/nm;w.mkdir(exist_ok=True);fam=st['fam'];pub=p/'environment/work'
 main='runtime.py' if fam=='compile' else 'semantics.py'
 inp=pub/'example.json';out=pub/'example-result.json'
 material='Base objective and interface:\n'+(p/'instruction.md').read_text()+'\nPublic logical acceptance/evaluation:\n'+(pub/main).read_text()+'\nInput shape (fixtures for your inspection only, do not disclose a seed or embed generation):\n'+(pub/'profiles.py').read_text()[:19000]+'\nExample logical job and valid result (previews):\n'+inp.read_text()[:1700]+'\n'+out.read_text()[:1700]
 try:
  prompt=(R/'prompts'/('bridge-'+side)).read_text()
  s,reason,u,_=chat([dict(role='system',content=prompt),dict(role='user',content=material)],'d',12500,.55,True,budget=2900)
  write(w/(side+'.raw'),s);sec=sections(s)
  k1,k2=('encode','load_input') if side=='source' else ('read_image','emit_image')
  a=code(sec.get('CONTRACT',s),k1);b=code(sec.get('PROGRAM',s),k2)
  assert a and b and (side!='source' or re.search(r'\bdef valid\s*\(',a))
  # Reject a public module that accidentally contains the inverse.
  assert not re.search(r'\bdef '+k2+r'\s*\(',a)
  write(w/(side+'.public.py'),a);write(w/(side+'.inverse.py'),b)
  print(time.strftime('%H:%M:%S'),nm,side,len(a),len(b),flush=True)
 except Exception as e:print('adapter failed',nm,side,str(e)[:100],flush=True)
def main():
 seen=set();pend={};rng=random.Random(203)
 with ThreadPoolExecutor(50) as ex:
  while not (R/'BRIDGE_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);nm=f.stem;p=R/'cand'/nm
    if st.get('fam') not in ('inv','opt','compile') or not p.is_dir() or not read(R/'adm'/f.name).get('ok'):continue
    if read(R/'probe'/f.name).get('ok')==False:continue
    for side in ('source','target'):
     k=(nm,side)
     if k in seen or (B/nm/(side+'.inverse.py')).exists():continue
     opts.append((rng.random(),p,st,side))
   opts.sort(key=lambda x:x[0])
   for _,p,st,side in opts[:max(0,50-len(pend))]:
    k=p.name,side;seen.add(k);pend[k]=ex.submit(author,p,st,side)
   time.sleep(3)
if __name__=='__main__':main()
