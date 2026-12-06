"""Feature table + scoring for all candidates.  from feat import table"""
import json, re, os, hashlib, math, glob
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; PROG=ROOT/'progress'
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def jload(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None
def pcount(a,b,n=400):
    # E[P(Bin(4,p)<=2)] for p~Beta(a,b)
    tot=0.0; w=0.0
    for i in range(n):
        p=(i+0.5)/n
        dens=p**(a-1)*(1-p)**(b-1)
        tot+=dens*(1-4*p**3*(1-p)-p**4); w+=dens
    return tot/w
def row(slug):
    d=CAND/slug
    if not (d/'instruction.md').exists(): return None
    cur=dg(d)
    try: nl=(d/'solution'/'solve.sh').read_text().count('\n')
    except Exception: nl=0
    r=dict(slug=slug,dg=cur,nl=nl,ilen=len((d/'instruction.md').read_text()))
    au=jload(PROG/f'{slug}.audit'); r['audited']=au is not None; r['audit_changed']=bool(au and au.get('changed'))
    r['qpass']=(PROG/f'{slug}.qpass').exists()
    fin=PROG/f'{slug}.final'; r['final']=fin.read_text().strip() if fin.exists() else None
    dp=df=0; dpa=dfa=0
    for f in (ROOT/'xs'/'d').glob(f'{slug}.*.json'):
        if not re.fullmatch(re.escape(slug)+r'\.\d+\.json',f.name): continue
        x=jload(f)
        if not x: continue
        valid=(x.get('dg')==cur) if 'dg' in x else f.stat().st_mtime>(d/'instruction.md').stat().st_mtime
        if valid:
            if x.get('ok'): dp+=1
            else: df+=1
        if x.get('ok'): dpa+=1
        else: dfa+=1
    r['dpass']=dp; r['dfail']=df; r['dpass_any']=dpa; r['dfail_any']=dfa
    q=jload(ROOT/'xs'/'q'/f'{slug}.0.json'); r['q1']=None if q is None else ('pass' if q.get('ok') else ('len' if q.get('reason')=='length' else 'fail'))
    a0=jload(ROOT/'ag0'/f'{slug}.json'); r['v0']=None if a0 is None else ('S' if a0.get('resolved') else 'F' if a0.get('finished_failure') else 'U')
    S=F=U=0; stS=stF=0
    for f in (ROOT/'ag').glob(f'{slug}.*.json'):
        if not re.fullmatch(re.escape(slug)+r'\.\d+\.json',f.name): continue
        x=jload(f)
        if not x: continue
        if x.get('dg')==cur:
            if x.get('resolved'): S+=1
            elif x.get('finished_failure'): F+=1
            else: U+=1
        else:
            if x.get('resolved'): stS+=1
            elif x.get('finished_failure'): stF+=1
    r.update(S=S,F=F,U=U,stS=stS,stF=stF)
    ad=jload(ROOT/'adm'/f'{slug}.json'); r['adm']=None if ad is None else (bool(ad.get('ok')) if ad.get('dg')==cur else 'stale'); r['adm_secs']=(ad or {}).get('seconds')
    ju=jload(ROOT/'judge'/f'{slug}.json')
    if ju and ju.get('dg')==cur and ju.get('ok') is not None:
        r['judge']=bool(ju.get('ok')); v=ju.get('verdict',{})
        r['jflags']=[k for k in ("complete","consistent","tests_relevant","no_shortcut","solution_computes","formats_exact","deps_pinned") if v.get(k) is not True]
    else: r['judge']=None; r['jflags']=[]
    # hardness (calibrated at T+106 from agent results by class: d-pass ~80% solved, blind-fail classes ~35% / ~0%)
    r['jfix']=any(bool(jf and jf.get('changed') and jf.get('new_dg')==cur) for jf in (jload(PROG/f'{slug}.jfix'),jload(PROG/f'{slug}.jfixq'),jload(PROG/f'{slug}.jfixd'),jload(PROG/f'{slug}.jfixm'),jload(PROG/f'{slug}.jfix3')))
    hist=(dp==0 and df==0)            # ticket changed after its last blind solve: fall back on the blind history of earlier versions
    P_,F_=(dpa,dfa) if hist else (dp,df)
    dlike=P_>0 and F_==0
    mixed=P_>0 and F_>0
    hard=P_==0 and F_>0
    if dlike: m=0.92 if nl<140 else 0.9 if nl<170 else 0.87 if nl<210 else 0.8
    elif mixed: m=0.8
    elif hard: m=(0.5 if hist else 0.2 if F_>=2 else 0.42)
    else: m=0.6 if r['audited'] else 0.7
    r['cls']='dpass' if dlike else 'mixed' if mixed else ('hard:'+str(r['final'] or 'chain')) if hard else 'open'
    a=2*m; b=2*(1-m)
    a+=S+stS*0.8+(0.8 if r['v0']=='S' else 0)+(1.5 if r['q1']=='pass' else 0)
    b+=F+stF*0.6+(0.5 if r['v0']=='F' else 0)+0.4*U
    r['phard']=pcount(a,b)
    # quality (deep judge pass flags ~55% of blind-fail class tickets: weigh it heavily)
    if dlike: ql=0.8
    elif mixed: ql=0.7
    elif hard: ql=0.6 if r['final']=='candidate' else 0.5 if r['final']=='revised' else 0.45
    elif r['audited']: ql=0.45
    else: ql=0.3
    if r['judge'] is True: ql*=1.1
    elif r['judge'] is False:
        ql*=0.55 if ('complete' in r['jflags'] or 'consistent' in r['jflags']) else 0.8
    j2=jload(ROOT/'judge2'/f'{slug}.json'); r['judge2']=None
    if j2 and j2.get('dg')==cur and j2.get('ok') is not None:
        r['judge2']=bool(j2.get('ok')); v2=j2.get('verdict',{})
        if r['judge2']: ql*=1.3
        elif any(v2.get(k) is not True for k in ('complete','consistent')): ql*=0.4
        else: ql*=0.8
    j3=jload(ROOT/'judge3'/f'{slug}.json'); r['judge3']=None
    if j3 and j3.get('dg')==cur and j3.get('ok') is not None:
        r['judge3']=bool(j3.get('ok')); v3=j3.get('verdict',{})
        if r['judge3']: ql*=1.15
        elif any(v3.get(k) is not True for k in ('complete','consistent')): ql*=0.5
    ql=min(0.92,ql)
    if (r['adm_secs'] or 0)>150: ql*=0.8
    r['pqual']=ql
    r['score']=r['phard']*ql
    return r
def table():
    rows=[]
    for d in sorted(CAND.iterdir()):
        if d.is_dir() and not d.name.startswith('.'):
            x=row(d.name)
            if x: rows.append(x)
    return rows
if __name__=='__main__':
    import collections,sys
    rows=table()
    c=collections.Counter()
    for r in rows:
        c['cand']+=1; c['audited']+=r['audited']; c['qpass']+=r['qpass']; c['final']+=bool(r['final'] or r['dpass']); c['dpass']+=bool(r['dpass'])
        c['agF']+=(r['F']>0 and r['S']==0); c['agS']+=(r['S']>0); c['judge_ok']+=(r['judge'] is True); c['judge_flag']+=(r['judge'] is False)
        c['v0S']+=(r['v0']=='S'); c['v0F']+=(r['v0']=='F'); c['adm_ok']+=(r['adm'] is True); c['adm_bad']+=(r['adm'] is False)
    print(dict(c))
    rows.sort(key=lambda r:-r['score'])
    for th in (0.6,0.5,0.4,0.3):
        print('score>=',th,sum(1 for r in rows if r['score']>=th))
    if len(sys.argv)>1:
        for r in rows[:int(sys.argv[1])]:
            print(f"{r['score']:.2f} ph={r['phard']:.2f} pq={r['pqual']:.2f} nl={r['nl']:3d} d={r['dpass']}/{r['dfail']} fin={r['final']} cls={r['cls']} v0={r['v0']} ag=S{r['S']}F{r['F']}U{r['U']} j={r['judge']} j2={r['judge2']} jfix={r['jfix']} {r['slug']}")
