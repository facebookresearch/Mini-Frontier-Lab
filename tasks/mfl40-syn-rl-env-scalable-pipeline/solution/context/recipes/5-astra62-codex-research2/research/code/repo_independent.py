"""Independently author new release workflow programs when the program-first lane is waiting for corroborating inputs."""
from pathlib import Path
import json,os,random,sys,time
from concurrent.futures import ThreadPoolExecutor
from pack import R,write
from sample import read
from modwrite import code
from routed_q import request
D=R/'repo-drafts'
def run(w):
 try:
  n=w.name;p=R/'cand'/n;old=(p/'solution/portable.py').read_text();new=(w/'increment.py').read_text()
  msg='Complete new implementation to exercise:\n'+new+'\nPrevious implementation used by these commands:\n'+old[:33000]+'\nRelease notes:\n'+(w/'release.md').read_text()+'\nOld file format examples:\n'+(p/'tests/cases.py').read_text()[:9000]
  if (w/'pack.error').is_file():msg+='\nLast field input construction failed on this actual observation; do not repeat it:\n'+(w/'pack.error').read_text()[-1400:]
  s,finish,*_=request([dict(role='system',content=(R/'prompts/increment-cases').read_text()+' Return concise actual Python code. Write 2–5 small fixture-building helpers and use purposeful loops to create a variety of valid scenarios. In args put only arguments starting with the actual subcommand, never the executable name.'),dict(role='user',content=msg)],7500,.45,False)
  v=code(s,'cases');assert len(v)>750 and finish=='stop';write(w/'q-cases.py',v)
  # Install the independent module only when the DeepSeek author has not supplied usable inputs.
  if not (w/'cases.py').is_file() or (w/'pack.error').is_file():
   write(w/'cases.py',v);write(w/'cases-source','independent-qwen');print(time.strftime('%H:%M:%S'),'independent repo inputs',n,len(v),flush=True)
 except Exception as e:write(w/'q-cases.error',repr(e));print('independent corpus not usable',w.name,str(e)[:90],flush=True)
def main():
 seen=set();pd={};rng=random.Random(8983)
 with ThreadPoolExecutor(11) as ex:
  while not (R/'REPOAUTHOR_STOP').exists():
   pd={n:f for n,f in pd.items() if not f.done()};opts=[]
   for f in D.glob('*/increment.py'):
    w=f.parent;n=w.name
    if n in seen or n in pd or (w/'q-cases.py').exists() or (w/'cases.py').exists() and not (w/'pack.error').exists():continue
    opts.append((rng.random(),n,w))
   for _,n,w in sorted(opts,reverse=True)[:max(0,11-len(pd))]:seen.add(n);pd[n]=ex.submit(run,w)
   time.sleep(4)
if __name__=='__main__':main()
