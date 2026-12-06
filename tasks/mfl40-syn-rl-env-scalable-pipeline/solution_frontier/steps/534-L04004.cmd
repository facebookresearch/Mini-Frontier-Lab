cat >routed_q.py <<'PY'
"""Use free batch capacity for independent short author/auditor calls; no setting of the official rollout changes."""
import json,urllib.request,time,random,threading
def capacity():
 m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode()
 def per(k,r):return float(next(l for l in m.splitlines() if l.startswith('vllm:'+k+'{engine="'+str(r)+'"')).rsplit(' ',1)[1])
 a=[]
 for r in (0,1):a.append((per('kv_cache_usage_perc',r)+.035*per('num_requests_waiting',r),r))
 return min(a)
def request(messages,max_tokens=2400,temperature=.18,json_mode=False,threshold=.77):
 for _ in range(100):
  try:
   load,r=capacity()
   if load<threshold:break
  except Exception:pass
  time.sleep(4.5)
 else:raise RuntimeError('replica occupied')
 j=dict(model='qwen38-27b',messages=messages,temperature=temperature,top_p=.95,max_tokens=max_tokens,chat_template_kwargs={'enable_thinking':False})
 if json_mode:j['response_format']={'type':'json_object'}
 data=json.dumps(j).encode();q=urllib.request.Request('http://127.0.0.1:8001/v1/chat/completions',data=data,headers={'Content-Type':'application/json','X-data-parallel-rank':str(r)})
 with urllib.request.urlopen(q,timeout=1500) as f:v=json.load(f)
 c=v['choices'][0];return c['message'].get('content',''),c.get('finish_reason'),v.get('usage',{}),''
PY
cat >repo_independent.py <<'PY'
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
PY
cat >>prompts/crossqa <<'EOF'
In compatibility ports, the native release is produced by compiling the supplied portable.py using pinned Cython and compared directly to Python in complete real transactions. It is possible to have a real native/portable discrepancy, but do not invent a different behavior for the native build without a concrete basis. A case generator constructs command lines; it does not assert the output of a command when the verifier derives that output live. Pretty formatting in a rendered Markdown JSON block is not a promise about exact whitespace where content equivalence explicitly parses JSON. A dead helper is not an externally required behavior. Check for an actual false statement in the field guide or task-specific summary, not for unasserted conformance to outside conventions.
EOF
python3 -B -m py_compile routed_q.py repo_independent.py
python3 -u repo_independent.py >logs/repo-independent 2>&1