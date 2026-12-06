"""Rank candidates, screen near-duplicates, optionally deliver.
   python3 select.py [--top 650] [--n 400] [--deliver] [--pairs]"""
import argparse, json, re, os, math, shutil, hashlib, time, collections, concurrent.futures as F
from pathlib import Path
import numpy as np
from feat import table, ROOT, CAND
P=argparse.ArgumentParser()
P.add_argument("--top",type=int,default=650);P.add_argument("--n",type=int,default=400);P.add_argument("--deliver",action="store_true")
P.add_argument("--pairs",action="store_true");P.add_argument("--k",type=int,default=3);P.add_argument("--thr",type=float,default=0.33);P.add_argument("--min",type=float,default=0.0);P.add_argument("--out",default="/app/output/tasks")
a=P.parse_args()
try: EXCL=set((ROOT/'ctl'/'exclude.txt').read_text().split())
except Exception: EXCL=set()
rows=[r for r in table() if (r['adm'] is True or (r['adm']=='stale' and not a.deliver)) and r['slug'] not in EXCL]
rows.sort(key=lambda r:(-r['score'],r['slug']))
pool_rows=rows[:a.top]
def ticket(slug):
    t=(CAND/slug/'instruction.md').read_text()
    cut=t.find("\n## Worked example and acceptance")
    return t[:cut] if cut>0 else t
docs=[ticket(r['slug']) for r in pool_rows]
tok=[re.findall(r"[a-z][a-z0-9_]{2,}",d.lower()) for d in docs]
df=collections.Counter()
for t in tok: df.update(set(t))
N=len(docs)
vocab={w:i for i,w in enumerate([w for w,c in df.items() if 2<=c<=0.5*N])}
M=np.zeros((N,len(vocab)),dtype=np.float32)
for i,t in enumerate(tok):
    c=collections.Counter(w for w in t if w in vocab)
    for w,k in c.items(): M[i,vocab[w]]=(1+math.log(k))*math.log(N/df[w])
M/= (np.linalg.norm(M,axis=1,keepdims=True)+1e-9)
S=M@M.T
np.fill_diagonal(S,0)
pairs=set()
for i in range(N):
    for j in np.argsort(-S[i])[:a.k]:
        if S[i,j]>=a.thr: pairs.add((min(i,j),max(i,j)))
print("pool",N,"similar pairs",len(pairs),"max sim",float(S.max()) if N else 0)
DUP=ROOT/'dup'
def key(x,y): return "__".join(sorted((x,y)))
def ask(i,j):
    from api import chat
    x,y=pool_rows[i]['slug'],pool_rows[j]['slug']
    f=DUP/(key(x,y)+'.json')
    if f.exists():
        try: return json.loads(f.read_text())['same']
        except Exception: pass
    SYS="You compare two programming tasks. Decide whether they pose the SAME core problem: the same underlying computation, algorithm or skill, even if the interface, file formats, field names, domain story or output layout differ. Tasks in the same domain that require different computations are NOT the same. Output only JSON: {\"same\": true|false, \"why\": \"...\"}"
    user=f"TASK A ({x}):\n{docs[i][:2600]}\n\n=========\nTASK B ({y}):\n{docs[j][:2600]}"
    try:
        body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=user)],"d",1500,0.1,True,budget=800)
        v=json.loads(re.search(r"\{.*\}",body,flags=re.S).group(0))
        same=bool(v.get('same'))
        f.write_text(json.dumps(dict(a=x,b=y,same=same,why=str(v.get('why'))[:300],sim=float(S[i,j]))))
        return same
    except Exception as e:
        return None
same=set()
if a.pairs:
    with F.ThreadPoolExecutor(max_workers=48) as pool:
        futs={pool.submit(ask,i,j):(i,j) for i,j in pairs}
        for fu in F.as_completed(futs):
            i,j=futs[fu]
            if fu.result(): same.add((i,j))
    print("LLM same-core pairs",len(same))
else:
    for i,j in pairs:
        f=DUP/(key(pool_rows[i]['slug'],pool_rows[j]['slug'])+'.json')
        if f.exists():
            try:
                if json.loads(f.read_text())['same']: same.add((i,j))
            except Exception: pass
        elif S[i,j]>=0.6: same.add((i,j))
adj=collections.defaultdict(set)
for i,j in same: adj[i].add(j); adj[j].add(i)
chosen=[]; dropped=[]
for i,r in enumerate(pool_rows):
    if len(chosen)>=a.n: break
    if r['score']<a.min: break
    if any(j in chosen for j in adj[i]): dropped.append(r['slug']); continue
    chosen.append(i)
sel=[pool_rows[i] for i in chosen]
print("selected",len(sel),"dropped as near-dup",len(dropped),"expected count %.1f"%sum(r['score'] for r in sel))
c=collections.Counter()
for r in sel:
    c['agF_only']+=(r['F']>0 and r['S']==0); c['agS']+=(r['S']>0); c['no_ag']+=(r['F']+r['S']==0); c['dpass']+=bool(r['dpass']); c['judge_ok']+=(r['judge'] is True); c['judge_flag']+=(r['judge'] is False); c['adm_ok']+=(r['adm'] is True); c['cls_'+r['cls']]+=1; c['jfix']+=r['jfix']; c['j2_ok']+=(r['judge2'] is True); c['j2_flag']+=(r['judge2'] is False)
print(dict(c))
(ROOT/'selected.json').write_text(json.dumps([dict(slug=r['slug'],score=r['score'],dg=r['dg']) for r in sel]))
if a.deliver:
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    keep={r['slug'] for r in sel}
    for d in out.iterdir():
        if d.is_dir() and d.name not in keep: shutil.rmtree(d)
    for r in sel:
        dst=out/r['slug']
        if dst.exists(): shutil.rmtree(dst)
        shutil.copytree(CAND/r['slug'],dst)
    print("delivered",len(list(out.iterdir())))
