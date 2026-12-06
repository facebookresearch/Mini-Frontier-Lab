import json,re,collections,glob,os,sys,time
from pathlib import Path
from feat import row, jload, ROOT
st=collections.defaultdict(lambda: collections.Counter())
recs=[]
for rd in glob.glob(str(ROOT/'stage'/'ag*'/'sample_*'/'run'/'*--seed-*')):
    p=Path(rd); lane=p.parts[-4][2:3]; stage=p.parts[-4]
    slug=p.name.split('--seed-')[0]
    r=jload(p/'result.json')
    if r is None:
        age=time.time()-p.stat().st_mtime
        st[lane]['pending']+=1; recs.append((lane,stage,slug,None,None,None)); continue
    cat=r.get('category'); ex=r.get('agent_exit'); secs=(r.get('timings') or {}).get('agent_seconds')
    st[lane][cat]+=1; recs.append((lane,stage,slug,cat,ex,secs))
for l in sorted(st): print(l,dict(st[l]))
# per-lane completeness and solve rate by nl for complete lanes
feat={}
def F(slug):
    if slug not in feat: feat[slug]=row(slug)
    return feat[slug]
def bucket(nl): return '<110' if nl<110 else '110-140' if nl<140 else '140-170' if nl<170 else '170-210' if nl<210 else '210+'
tab=collections.defaultdict(lambda: collections.Counter())
for lane,stage,slug,cat,ex,secs in recs:
    f=F(slug)
    if not f: continue
    mode='v0' if lane in 'VWX' else 'fin'
    if cat is None: out='P'
    elif cat=='resolved': out='S'
    elif cat=='unresolved': out='F'
    else: out='I'
    tab[(mode,bucket(f['nl']))][out]+=1
    cls='dpass' if f['dpass'] else (f['final'] or 'none')
    tab[(mode,'cls:'+cls)][out]+=1
    tab[(mode,'dfail:%d'%min(f['dfail'],3))][out]+=1
    tab[(mode,'lane:'+lane)][out]+=1
for k in sorted(tab): 
    c=tab[k]; n=c['S']+c['F']
    print(k, dict(c), 'solve=%.2f'%(c['S']/n) if n else '')
# exit kinds and time of unresolved
ex=collections.Counter((cat,exi) for _,_,_,cat,exi,_ in recs if cat)
print(ex)
import statistics
for cat in ('resolved','unresolved'):
    s=[x[5] for x in recs if x[3]==cat and x[5]]
    if s: print(cat,'n',len(s),'median secs',statistics.median(s),'p90',sorted(s)[int(len(s)*0.9)])
