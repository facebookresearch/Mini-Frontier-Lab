"""Rank the admitted candidates by estimated P(27B solves <= 2 of 4) x P(judge accepts), screen near-duplicates
(TF-IDF neighbours confirmed by a DeepSeek same-core-problem call), write the ranking and deliver.
   python3 final.py [--pairs] [--deliver] [--n 400] [--thr 0.33]"""
import argparse, json, re, math, collections, time, sys, subprocess, concurrent.futures as F
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tmp/forge')
import state
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; DUP=ROOT/'dup'; DUP.mkdir(exist_ok=True)
P=argparse.ArgumentParser(); P.add_argument("--pairs",action="store_true"); P.add_argument("--deliver",action="store_true")
P.add_argument("--n",type=int,default=400); P.add_argument("--plan-ph",type=float,default=0.2); P.add_argument("--plan-ph-easy",type=float,default=0.05); P.add_argument("--thr",type=float,default=0.33); P.add_argument("--k",type=int,default=3)
a=P.parse_args()
PLAN_PH=a.plan_ph; PLAN_PH_EASY=a.plan_ph_easy
st=state.load()
def cls(c):
    pr=state.jload(ROOT/'prune'/f"{c['slug']}.json")
    if c['plan']: return 'plan'
    if not pr: return 'nocov'
    if pr['status'] in ('covered','perf-uncovered'): return 'covered-pass' if (pr.get('full_before') or 0)>0 else 'covered-nopass'
    if pr['status'] in ('pruned','p2-pruned'): return 'pruned-pass' if (pr.get('full_after') or 0)>0 else 'pruned-nopass'
    return pr['status']    # kept-hard, gap
# P(27B solves <= 2 of 4): measured per-attempt solve rates by class (r01/r02/r04/r05/r06), see REPORT section 3
PH={'covered-pass':0.10,'covered-nopass':0.55,'pruned-nopass':0.6,'pruned-pass':0.2,'kept-hard':0.85,'gap':0.8,'plan':PLAN_PH,'nocov':0.45}
# P(real judge accepts): recipe 1 priors (1/3 of 27B-failed tasks, 6/7 of solved ones) moved by the own-judge verdict
PJ={'covered-pass':(0.85,0.9,0.7),'covered-nopass':(0.55,0.7,0.4),'pruned-nopass':(0.55,0.7,0.4),'pruned-pass':(0.7,0.85,0.55),
    'kept-hard':(0.33,0.6,0.25),'gap':(0.3,0.55,0.22),'plan':(0.7,0.8,0.45),'nocov':(0.45,0.7,0.3)}
import glob as _glob
AGR=collections.defaultdict(list)
for _f in _glob.glob(str(ROOT/'ag/*.json')):
    _j=state.jload(_f)
    if _j: AGR[_j['slug']].append(_j)
def agent_results(c,k):
    """Finished 27B attempts that are evidence for the CURRENT files: same digest, or an earlier version whose graded
    cases are the same (text rewrites only), or - for failures - an earlier version with fewer cases."""
    pr=state.jload(ROOT/'prune'/f"{c['slug']}.json") or {}
    out=[]
    for j in AGR.get(c['slug'],[]):
        r=bool(j.get('resolved')); ff=bool(j.get('finished_failure'))
        if not (r or ff): continue
        cur=j.get('dg')==c['dg']; run=j.get('run') or ''
        if cur: out.append((r,True)); continue
        if pr.get('mined'):
            if run>='r06' or not r: out.append((r,False))      # solves before mining say nothing about the mined set
        elif k in ('pruned-nopass','pruned-pass'):
            if run>='r04': out.append((r,False))                 # r01/r02 graded the unpruned sets
        else: out.append((r,False))
    return out
def p_hard(c):
    k=cls(c); base=PH.get(k,0.45)
    if k=='plan' and (c['qf']>0 or c['df']>0): base=PLAN_PH_EASY      # r05: every finished attempt on a plan task resolved it (17 of 17 at T+141 min)
    elif k=='plan' and c['qn']+c['dn']>=2: base=PLAN_PH+0.1          # blind programs tried and none reaches every target
    res=agent_results(c,k)
    if not res: return base
    vals=[r for r,_ in res]; s=sum(vals)
    if len(vals)>=2: v=0.9 if s==0 else (0.5 if s<len(vals) else 0.1)
    else: v=(base+(0.2 if vals[0] else 0.9))/2
    if not any(cur for _,cur in res) and c['nchanged']: v=(v+base)/2      # measured on an earlier text
    if s==len(vals): v=min(v,base)                                        # only solves observed: never raise above the class value
    return v
def p_judge(c):
    prior,acc,rej=PJ.get(cls(c),(0.45,0.7,0.3))
    if c['jok'] is True: return acc
    if c['jok'] is False: return rej+(0.05 if c['nchanged'] else 0)
    return prior+(0.05 if c['nchanged'] else 0)
rows=[dict(c,cls=cls(c),ph=p_hard(c),pj=p_judge(c)) for c in st.values() if c['adm']]
for r in rows: r['score']=r['ph']*r['pj']
rows.sort(key=lambda r:(-r['score'],r['slug']))
def ticket(slug):
    t=(CAND/slug/'instruction.md').read_text()
    cut=max(t.find("\n## Worked example and acceptance"),t.find("\n## Acceptance"))
    return t[:cut] if cut>0 else t
docs=[ticket(r['slug']) for r in rows]
tok=[re.findall(r"[a-z][a-z0-9_]{2,}",d.lower()) for d in docs]
df=collections.Counter()
for t in tok: df.update(set(t))
N=len(docs)
vocab={w:i for i,w in enumerate([w for w,c in df.items() if 2<=c<=0.5*N])}
M=np.zeros((N,len(vocab)),dtype=np.float32)
for i,t in enumerate(tok):
    c=collections.Counter(w for w in t if w in vocab)
    for w,k in c.items(): M[i,vocab[w]]=(1+math.log(k))*math.log(N/df[w])
M/=(np.linalg.norm(M,axis=1,keepdims=True)+1e-9)
S=M@M.T; np.fill_diagonal(S,0)
pairs=set()
for i in range(N):
    for j in np.argsort(-S[i])[:a.k]:
        if S[i,j]>=a.thr: pairs.add((min(i,j),max(i,j)))
print("pool",N,"similar pairs",len(pairs),"max sim %.2f"%(float(S.max()) if N else 0))
def key(x,y): return "__".join(sorted((x,y)))
SYS=("You compare two programming tasks. Decide whether they pose the SAME core problem: the same underlying computation, algorithm or skill, even if the interface, file formats, field names, domain story or output layout differ. Tasks in the same domain that require different computations are NOT the same. "
     'Answer with JSON only: {"same": true|false, "why": "<one sentence>"}')
def ask(i,j):
    from api import chat
    x,y=rows[i]['slug'],rows[j]['slug']
    f=DUP/(key(x,y)+'.json')
    if f.exists():
        try: return json.loads(f.read_text())['same']
        except Exception: pass
    user=f"TASK A ({x}):\n{docs[i][:2600]}\n\n=========\nTASK B ({y}):\n{docs[j][:2600]}"
    try:
        body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=user)],"q",600,0.1,False)
        v=json.loads(re.search(r"\{.*\}",body,flags=re.S).group(0)); same=bool(v.get('same'))
        f.write_text(json.dumps(dict(a=x,b=y,same=same,why=str(v.get('why'))[:300],sim=float(S[i,j]))))
        return same
    except Exception as e:
        return None
same=set()
if a.pairs:
    with F.ThreadPoolExecutor(max_workers=32) as pool:
        futs={pool.submit(ask,i,j):(i,j) for i,j in pairs}
        for fu in F.as_completed(futs):
            if fu.result(): same.add(futs[fu])
else:
    for i,j in pairs:
        f=DUP/(key(rows[i]['slug'],rows[j]['slug'])+'.json')
        if f.exists():
            try:
                if json.loads(f.read_text())['same']: same.add((i,j))
            except Exception: pass
        elif S[i,j]>=0.6: same.add((i,j))
print("same-core pairs",len(same),[(rows[i]['slug'],rows[j]['slug']) for i,j in sorted(same)][:12])
adj=collections.defaultdict(set)
for i,j in same: adj[i].add(j); adj[j].add(i)
chosen=[]; dropped=[]
for i,r in enumerate(rows):
    if len(chosen)>=a.n: break
    if any(j in chosen for j in adj[i]): dropped.append(r['slug']); continue
    chosen.append(i)
sel=[rows[i] for i in chosen]
print("selected",len(sel),"of",N,"dropped as near-duplicates",len(dropped),"expected count %.1f"%sum(r['score'] for r in sel))
c=collections.Counter()
for r in sel: c[(r['method'],r['cls'])]+=1
print(sorted(c.items()))
(ROOT/'selected.json').write_text(json.dumps([dict(slug=r['slug'],score=round(r['score'],3),ph=r['ph'],pj=r['pj'],cls=r['cls'],method=r['method'],dg=r['dg'],jok=r['jok']) for r in sel]))
(ROOT/'ctl'/'rank_final.txt').write_text("\n".join(r['slug'] for r in sel)+"\n")
(ROOT/'ctl'/'dropped_dups.txt').write_text("\n".join(dropped)+"\n")
if a.deliver:
    print(subprocess.run(["python3",str(ROOT/"deliver.py"),str(ROOT/'ctl'/'rank_final.txt'),"--max",str(a.n)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout[-600:])
