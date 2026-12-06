"""Experiment plumbing. The retained recipe contains code only; samples/checkpoints go under work."""
from pathlib import Path
import os, sys, json, time, random, hashlib, collections, shutil, threading
ROOT=Path('/var/log/rsi/recipe')
W=Path('/app/work')
X=W/'contrast'
D=X/'data'
P=Path('/app/dev')
Q=W/'q'
G=W/'gen'
J=W/'judged'
S=W/'runs'
C=['pirate','butler','science_teacher','terse_engineer','rhyming_poet']
SHORT=dict(zip(C,['pir','but','sci','eng','poe']))
for p in [X,D]: p.mkdir(parents=True,exist_ok=True)
def read(p):
    # JSONL is LF-delimited. str.splitlines() also splits legal U+2028 inside a
    # JSON string, including one verbatim public dev_collect question.
    with Path(p).open() as src:return [json.loads(l) for l in src if l.strip()]
def write(p,rows):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid())+'.'+str(threading.get_ident()))
    with tmp.open('w') as f:
        for x in rows: f.write(json.dumps(x,ensure_ascii=False)+'\n')
    os.replace(tmp,p)
def note(*x):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*x,flush=True)
def waitfor(f,limit=39600):
    begin=time.monotonic()
    while not f():
        if time.monotonic()-begin>limit: raise TimeoutError(f)
        time.sleep(4)
def job(j,prio='3e'):
    assert j['id'].startswith('zy'), j['id']
    if os.environ.get('RSI_FIXED')=='1':
        from replaycfg import apply
        j=apply(j)
    name=f"{prio}_{j['id']}.json"
    if any(next((Q/d).glob('*_'+j['id']+'.json'),None) is not None for d in ['done','running','pending','failed']): return j['id']
    tmp=Q/(name+str(os.getpid())+'.'+str(threading.get_ident())+'.tmp')
    tmp.write_text(json.dumps(j))
    os.replace(tmp,Q/'pending'/name)
    return j['id']
def gen(i,c,qs,seed=375,method='prompted',prio='3e',batch=40,**kw):
    return job(dict(id='zy'+i,character=c,prompts=str(qs),seed=seed,method=method,batch=batch,**kw),prio)
def done(i): return any((Q/'done').glob('*_'+i+'.json'))
def join(ids):
    retry=collections.Counter()
    def ready():
        for i in ids:
            if done(i):continue
            for p in (Q/'failed').glob('*_'+i+'.json'):
                if retry[i]>=1:raise RuntimeError('job failed twice: '+i)
                d=json.loads(p.read_text())
                if 'batch' in d:d['batch']=max(4,d['batch']//2)
                if 'args' in d and 'budget' in d['args']:d['args']['budget']=max(1536,int(d['args']['budget']*.7))
                p.write_text(json.dumps(d))
                p.rename(Q/'pending'/p.name)
                retry[i]+=1
            return False
        return True
    waitfor(ready)
def train(i,c,files,init=None,prio='3e',module='train',**args):
    a=dict(character=c,train=','.join(map(str,files)),val='',layers='8,16,24',out=str(S/i),steps=350,
           warmup=20,lr=.014,budget=5000,eval_every=100,max_len=2400,kl=1.,ce=1.,seed=701)
    if init:a['init']=str(init)
    a.update(args)
    return job(dict(id='zyt_'+i,method='train',module=module,args=a),prio)
def stable(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')
def splits():
    from itertools import chain
    sys.path.insert(0,'/app')
    from steering.capability import make_items
    for sp in ['free','sweep','collect']:write(D/(sp+'.jsonl'),read(P/('dev_'+sp+'.jsonl')))
    # Prior code uses these generator seeds for distillation and monitoring; remove exact duplicates.
    seen=set(r['prompt'] for sp in ['cap','cap_extra'] for r in read(P/('dev_'+sp+'.jsonl')))
    for seed in [3333,4444,5555,6666,7777]:
        seen.update(r['prompt'] for r in make_items(1500,seed))
    for seed,n,name in [(541919,512,'caps'),(895901,768,'capc'),(672041,800,'captrain')]:
        out=[]
        for r in make_items(2*n,seed):
            if r['prompt'] not in seen:
                seen.add(r['prompt']);out.append(r)
            if len(out)==n:break
        assert len(out)==n
        write(D/(name+'.jsonl'),out)
if __name__=='__main__':splits()
