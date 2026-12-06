"""Markdown tables for REPORT.md from the pipeline state (no hand-typed numbers).  python3 report_tables.py"""
import json, collections, re, sys, time, subprocess
from pathlib import Path
sys.path.insert(0,'/tmp/forge')
import state
ROOT=Path('/tmp/forge'); START=int(open('/tmp/start_time').read().strip())
st=state.load()
def jl(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None
def klass(slug,snap='prune'):
    c=st.get(slug)
    if c and c['plan']: return 'plan (B2)'
    pr=jl(ROOT/snap/f'{slug}.json')
    if not pr: return 'no coverage yet'
    s=pr['status']
    if s in ('covered','perf-uncovered'):
        base='covered, some blind program passes all' if (pr.get('full_before') or 0)>0 else 'covered, no blind program passes all'
        return base+(' [mined]' if pr.get('mined') else '')
    if s in ('pruned','p2-pruned'): return ('pruned (all uncovered removed)' if s=='pruned' else 'P2-pruned (judge-cited uncovered removed)')+(', some pass' if (pr.get('full_after') or 0)>0 else ', none pass')
    return {'kept-hard':'kept-hard (uncovered cases kept)','gap':'gap (worked example or most cases uncovered)'}.get(s,s)
out=[]
def table(title,head,rows):
    out.append(f"\n**{title}**\n"); out.append("| "+" | ".join(head)+" |"); out.append("|"+"---|"*len(head))
    for r in rows: out.append("| "+" | ".join(str(x) for x in r)+" |")
out.append(f"_Generated at T+{(time.time()-START)/60:.0f} min by `report_tables.py`._")
# 1. funnel per method
M=['A1','A2','A3','perf','plan']
drafts={'A1':'raw_a1','A2':'raw_a2','A3':'raw_a3','perf':'rawperf','plan':'rawplan'}
rows=[]
for m in M:
    cs=[c for c in st.values() if c['method']==m]
    nd=len(list((ROOT/drafts[m]).glob('*.txt')))
    adm=[c for c in cs if c['adm']]
    jf=[c for c in cs if c['jfirst'] is not None]; jc=[c for c in cs if c['jok'] is not None]
    ag=[(r,ff) for c in cs for (_,r,ff) in c['ag_all'] if r or ff]
    rows.append((m,nd,len(cs),len(adm),f"{sum(1 for c in jf if c['jfirst'])}/{len(jf)}",f"{sum(1 for c in jc if c['jok'])}/{len(jc)}",sum(1 for c in cs if c['nchanged']),
                 f"{sum(1 for r,_ in ag if r)}/{len(ag)}" if ag else "–"))
table("Funnel per writing method",["method","drafts","candidates packaged","admitted (current files)","own judge: first text accepted/judged","own judge: current text accepted/judged","instructions rewritten","27B finished attempts resolved/all"],rows)
# 2. classes
cnt=collections.Counter(); jacc=collections.defaultdict(lambda:[0,0]); agc=collections.defaultdict(lambda:[0,0,0])
for c in st.values():
    if not c['adm']: continue
    k=klass(c['slug']); cnt[k]+=1
    if c['jok'] is not None: jacc[k][0]+=1; jacc[k][1]+=1 if c['jok'] else 0
rows=[(k,cnt[k],f"{jacc[k][1]}/{jacc[k][0]}") for k in sorted(cnt)]
table("Admitted candidates by coverage class (current files) and own-judge verdict on the current text",["class","admitted","own judge accepted/judged"],rows)

# 2b. method x class
mc=collections.defaultdict(collections.Counter)
for c in st.values():
    if c['adm']: mc[klass(c['slug'])][c['method']]+=1
table("Admitted candidates: coverage class by writing method",["class"]+M,[[k]+[mc[k][m] for m in M] for k in sorted(mc)])
# 2c. own judge by text version
import hashlib
def idg_with(task,text):
    h=hashlib.sha256(); h.update(text)
    for p in sorted((task/"environment").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
ver=collections.defaultdict(lambda:[0,0]); rescued=collections.defaultdict(lambda:[0,0]); cov=collections.defaultdict(lambda:[0,0,0])
for slug,c in st.items():
    recs=[]
    for f in (ROOT/'judge').glob(slug+'.*.json'):
        r=jl(f)
        if r and r.get('slug')==slug and r.get('ok') is not None: recs.append(r)
    recs.sort(key=lambda r:int(r['round']))
    seen=[]
    last={}
    for r in recs:
        if r['idg'] not in seen: seen.append(r['idg'])
        last[min(len(seen)-1,2)]=r['ok']          # latest verdict per candidate and text version
    for v,ok in last.items():
        ver[(c['method'],v)][0]+=1; ver[(c['method'],v)][1]+=1 if ok else 0
    if recs and not recs[0]['ok'] and len(seen)>1:
        rescued[c['method']][0]+=1; rescued[c['method']][1]+=1 if recs[-1]['ok'] else 0
    # blind full pass on the first text versus the current text (only candidates whose instruction was rewritten)
    first=ROOT/'history'/f'{slug}.instruction_pre_fix0.md'
    if first.exists() and not c['plan']:
        i0=idg_with(ROOT/'candidates'/slug,first.read_bytes()); i1=c['idg']
        full={i0:[0,0],i1:[0,0]}
        for f in (ROOT/'cov').glob(slug+'.*.json'):
            r=jl(f)
            if r and r.get('slug')==slug and r.get('idg') in full and r.get('cases'): full[r['idg']][0]+=1; full[r['idg']][1]+=1 if r.get('ok') else 0
        if i0!=i1 and full[i0][0]>=2 and full[i1][0]>=2:
            cov[c['method']][0]+=1; cov[c['method']][1]+=1 if full[i0][1] else 0; cov[c['method']][2]+=1 if full[i1][1] else 0
table("Own judge by text version (v0 = first text, v1/v2 = after one/two changes of the instruction; latest verdict per candidate and version; for plan tasks the inserted pass-condition note counts as a change); accepted/judged",["method","v0","v1","v2"],
      [[m]+[f"{ver[(m,v)][1]}/{ver[(m,v)][0]}" for v in (0,1,2)] for m in M])
table("Spec loop: candidates whose first text was rejected and that were judged again after a rewrite",["method","re-judged","accepted at the latest verdict"],[[m,rescued[m][0],rescued[m][1]] for m in M if rescued[m][0]])
table("Rewritten candidates with >=2 blind programs on both the first and the current text: does some blind program pass every case?",["method","candidates","first text: yes","current text: yes"],[[m]+cov[m] for m in M if cov[m][0]])
# 3. agent attempts by run and class at the time
runs={'r01':('raw first texts','prune_snap_pre_mine'),'r02':('raw first texts','prune_snap_pre_mine'),'r04':('hard-and-covered / pruned-none-pass classes','prune_snap_pre_mine'),'r05':('plan B2 tasks','prune'),'r06':('mined / final texts','prune')}
tab=collections.defaultdict(lambda:[0,0,0,0]); tasks=collections.defaultdict(set); solved=collections.defaultdict(lambda:collections.defaultdict(list))
for f in sorted((ROOT/'ag').glob('*.json')):
    r=jl(f)
    if not r: continue
    slug,seed,run=f.name[:-5].split('.')[:3]
    snap=runs.get(run,('', 'prune'))[1]
    k=(run,klass(slug,snap))
    t=tab[k]; t[0]+=1; t[1]+=1 if r['resolved'] else 0; t[2]+=1 if r['finished_failure'] else 0; t[3]+=0 if (r['resolved'] or r['finished_failure']) else 1
    if r['resolved'] or r['finished_failure']: solved[k][slug].append(bool(r['resolved']))
rows=[]
for k,v in sorted(tab.items()):
    ts=solved[k]; never=sum(1 for s,x in ts.items() if not any(x)); 
    rows.append((k[0],runs.get(k[0],('',))[0],k[1],v[1]+v[2],v[1],v[2],v[3],f"{never}/{len(ts)}"))
table("Qwen3.8-27B agent attempts (harness, 100 steps, temperature 1.0), finished attempts only",["run","texts","class","finished","resolved","finished failures","other (infra/unknown)","tasks never solved / tasks with a finished attempt"],rows)
# 4. mining
mr=[jl(f) for f in (ROOT/'minerec').glob('*.json')]; mr=[r for r in mr if r]
c=collections.Counter(r.get('status') for r in mr)
allpass=sum(1 for r in mr if r.get('status')=='none' and r.get('okc') and all(x==r['solvers'] for x in r['okc']))
novalid=sum(1 for r in mr if r.get('status')=='none' and not r.get('okc'))
mined=[r for r in mr if r.get('status')=='mined']
to0=sum(1 for r in mined if (r.get('full_before') or 0)>0 and r.get('full_after')==0)
low=sum(1 for r in mined if (r.get('full_after') or 0)<(r.get('full_before') or 0) and r.get('full_after')!=0)
same=sum(1 for r in mined if (r.get('full_after') or 0)>=(r.get('full_before') or 0))
noq=c.get('none',0)-allpass-novalid
table("Method M (case mining) outcomes",["candidates processed","cases added","of those: no blind program passes all any more","fewer perfect programs but some left","perfect programs unchanged (first batch, old rule)","every new case passed by every program","new cases fail only already-imperfect programs or are reproduced by too few","no valid new case","run failed / no code / other"],
      [(len(mr),len(mined),to0,low,same,allpass,noq,novalid,sum(v for k,v in c.items() if k not in ('mined','none')))])
# 5. fixes
fx=collections.Counter()
for c in st.values():
    fx[(c['method'],c['nchanged'])]+=1
print("\n".join(out))
