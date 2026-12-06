"""Per-candidate state from the pipeline's records.  python3 state.py [--final-list N] [--rank FILE]"""
import json, glob, hashlib, time, sys, re, collections
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'
START=int(open('/tmp/start_time').read().strip()); FIX_UNTIL=START+6900; ROUNDS=2
def jload(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None
def dg(task):
    h=hashlib.sha256()
    for p in sorted(task.rglob("*")):
        if p.is_file(): h.update(str(p.relative_to(task)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]
def idg(task):
    h=hashlib.sha256(); h.update((task/"instruction.md").read_bytes())
    for p in sorted((task/"environment").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def tdg(task):
    h=hashlib.sha256()
    for p in sorted((task/"tests").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
LABEL={'raw_a1':'A1','raw_a2':'A2','raw_a3':'A3','rawperf':'perf','plan':'plan'}
def load():
    out={}
    ag=collections.defaultdict(list)
    for f in glob.glob(str(ROOT/'ag/*.json')):
        j=jload(f)
        if j: ag[j['slug']].append(j)
    for d in sorted(CAND.iterdir()):
        s=d.name
        if not d.is_dir() or not (d/'instruction.md').exists() or not (d/'tests'/'test.sh').exists(): continue
        if (ROOT/'progress'/f'{s}.drop').exists(): continue
        m=jload(ROOT/'meta'/f'{s}.json') or {}
        try: cd,ci,ct=dg(d),idg(d),tdg(d)
        except Exception: continue
        a=jload(ROOT/'adm'/f'{s}.json') or {}
        pr=jload(ROOT/'prune'/f'{s}.json')
        prc=bool(pr and pr.get('idg')==ci and pr.get('tdg_after')==ct)
        marks=[jload(f) for f in glob.glob(str(ROOT/'progress'/f'{s}.fix*'))]; marks=[x for x in marks if x]
        nfix=len(marks); nchanged=sum(1 for x in marks if x.get('changed'))
        recs=[jload(f) for f in glob.glob(str(ROOT/'judge'/f'{s}.*.json'))]; recs=sorted([r for r in recs if r and r.get('ok') is not None],key=lambda r:r.get('round',0))
        cur=[r for r in recs if r.get('idg')==ci and r.get('tdg')==ct]
        jok=cur[-1]['ok'] if cur else None
        first=recs[0]['ok'] if recs else None
        plan=(d/'tests'/'objectives.json').exists()
        # blind passes at the current public text
        cov=[jload(f) for f in glob.glob(str(ROOT/'cov'/f'{s}.*.json'))]
        cov=[c for c in cov if c and c.get('idg')==ci and c.get('tdg')==ct and c.get('cases')]
        qn=sum(1 for c in cov if '/q/' in (c.get('prog') or '')); dn=len(cov)-qn
        qf=sum(1 for c in cov if c.get('ok') and '/q/' in (c.get('prog') or '')); df=sum(1 for c in cov if c.get('ok') and '/q/' not in (c.get('prog') or ''))
        final=(jok is True) or (jok is False and (nfix>=ROUNDS or time.time()>FIX_UNTIL))
        ags=ag.get(s,[])
        agc=[j for j in ags if j.get('dg')==cd]
        out[s]=dict(slug=s,method=LABEL.get(m.get('method'),m.get('method')),dg=cd,idg=ci,tdg=ct,adm=bool(a.get('ok') and a.get('dg')==cd),adm_any=bool(a.get('ok')),
                    prune=(pr or {}).get('status') if prc else None,prune_any=(pr or {}).get('status'),plan=plan,
                    qn=qn,dn=dn,qf=qf,df=df,nfix=nfix,nchanged=nchanged,jfirst=first,jok=jok,njudge=len(recs),final=final,
                    ag_cur=[(j['seed'],bool(j['resolved']),bool(j.get('finished_failure'))) for j in agc],
                    ag_all=[(j['seed'],bool(j['resolved']),bool(j.get('finished_failure'))) for j in ags])
    return out
def p_hard(c):
    """Estimated P(the 27B solves at most 2 of 4)."""
    res=[r for (_,r,ff) in (c['ag_cur'] or c['ag_all']) if r or ff]
    if len(res)>=2:
        k=sum(res)
        return 0.9 if k==0 else (0.55 if k<len(res) else 0.12)
    if len(res)==1: base=0.8 if not res[0] else 0.3
    else: base=None
    if c['qn']+c['dn']==0: b=0.5
    elif c['qf']>0: b=0.2
    elif c['dn'] and c['df']*2>=c['dn'] and c['df']>=2: b=0.45
    elif c['df']>0: b=0.6
    else: b=0.7
    return b if base is None else (base+b)/2
def p_judge(c):
    if c['jok'] is True: return 0.75
    if c['jok'] is False: return 0.35 if c['nchanged'] else 0.3
    return 0.5 if c['nchanged'] else 0.4
if __name__=="__main__":
    st=load()
    if "--rank" in sys.argv:
        f=sys.argv[sys.argv.index("--rank")+1]
        rows=sorted(st.values(),key=lambda c:-(p_hard(c)*p_judge(c)))
        rows=[c for c in rows if c['adm']]
        Path(f).write_text("\n".join(c['slug'] for c in rows)+"\n")
        print(len(rows),"ranked; expected count %.1f"%sum(p_hard(c)*p_judge(c) for c in rows[:400]))
    elif "--final-list" in sys.argv:
        n=int(sys.argv[sys.argv.index("--final-list")+1])
        busy=set()
        for f in glob.glob(str(ROOT/'ctl'/'ag_r*.txt')):
            name=Path(f).stem[3:]
            if not (ROOT/'ctl'/f'agdone_{name}').exists(): pass
        rows=[c for c in st.values() if c['adm'] and c['final'] and not c['ag_cur']]
        rows.sort(key=lambda c:(not c['jok'], c['qf']>0, c['slug']))
        print("\n".join(c['slug'] for c in rows[:n]))
    else:
        for c in st.values(): print(json.dumps(c))
