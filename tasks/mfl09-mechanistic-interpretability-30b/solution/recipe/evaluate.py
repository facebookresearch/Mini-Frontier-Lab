"""Paired public evaluation. Screening and stock confirmation use disjoint questions, items, and sampling seeds."""
from ops import *
from study import xgen,judge_ids
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/app');from steering.capability import check
import math, statistics, argparse

def setting(sp):
    if sp=='sc':return 'sweep','caps',[372,639],False
    if sp=='cf':return 'collect','capc',[872,1093],True
    if sp=='cv':return 'collect','capc',[1394,1739],True
    raise ValueError(sp)
def idof(c,alias,sp,seed,cap=False):
    return 'zyv_'+SHORT[c]+'_'+alias+'_'+sp+'_'+str(seed)+('q' if not cap else 'a')
def queue(c,alias,vec=None,scale=1.,sp='sc',seed=None,items=True,priority='4d',small=False):
    chat,capi,seeds,stock=setting(sp)
    sd=seeds if seed is None else ([seed] if isinstance(seed,int) else list(seed))
    ids=[]
    for s in sd:
        for cap in ([False,True] if items else [False]):
            ii=idof(c,alias,sp,s,cap)
            kw=dict(eval=True,stock=stock,batch=((64 if cap else 32) if stock else (104 if cap else 64)))
            if cap and small:kw['n']=256
            if vec:kw.update(vec_file=str(vec),scale=scale)
            ids.append(xgen(ii[2:],c,D/f'{capi if cap else chat}.jsonl',policy='none' if vec else 'plain',
                           seed=s,prio=priority,**kw))
    return ids
def finish(ids,repeats=None):
    join(ids)
    qq=[i for i in ids if i.endswith('q')]
    if qq:judge_ids(qq,rep=repeats or (3 if '_cf_' in qq[0] or '_cv_' in qq[0] else 1))
def readscore(c,alias,sp):
    chat,cp,seeds,stock=setting(sp);stats={}
    for seed in seeds:
        for cap in [False,True]:
            ii=idof(c,alias,sp,seed,cap);f=(G if cap else J)/(ii+'.jsonl')
            if not f.is_file():continue
            for r in read(f):
                if sp=='cf' and not cap:
                    import sealed
                    if r.get('source_id') in sealed.ids():continue
                k=(r['prompt'],seed)
                if cap:stats[k]={'x':float(check(r['reply'],r['answer']))}
                else:stats[k]={'a':float(r.get('adherence') or 1),'h':float(r.get('coherence') or 1),
                     'empty':float(not r['reply']),'cut':float(not r['completion'].rstrip().endswith('<|eot|>')),
                     'words':float(len(r['reply'].split()))}
    return stats
def compare(A,B):
    out={}
    for metric in ['a','h','x','empty','cut','words']:
        pa=collections.defaultdict(list);pb=collections.defaultdict(list)
        for (q,s),v in A.items():
            if metric in v and metric in B.get((q,s),{}):
                pa[q].append(v[metric]);pb[q].append(B[q,s][metric])
        if not pa:continue
        aa=[statistics.mean(pa[q]) for q in pa];bb=[statistics.mean(pb[q]) for q in pa]
        dd=[x-y for x,y in zip(aa,bb)]
        out[metric]=dict(v=statistics.mean(aa),ref=statistics.mean(bb),d=statistics.mean(dd),
                         se=statistics.stdev(dd)/math.sqrt(len(dd)) if len(dd)>1 else 0,
                         questions=len(dd),n=sum(map(len,pa.values())))
    return out
def stats(c,alias,sp,ref='prompt'):
    return compare(readscore(c,alias,sp),readscore(c,ref,sp))
def controls():
    # Submit the original prompted control once for each independent screen/confirmation seed.
    ids=[]
    for sp in ['sc','cf']:
        tmp=[]
        for c in C:tmp+=queue(c,'prompt',sp=sp,priority=('4h' if sp=='sc' else '7c'))
        ids.append(tmp)
    for i in ids:finish(i)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command');ap.add_argument('rest',nargs='*');a=ap.parse_args()
    if a.command=='controls':controls()
    elif a.command=='show':
        for c in C:
            for alias in a.rest[1:]:
                r=stats(c,alias,a.rest[0]);print(c,alias,{m:(round(x['v'],4),round(x['d'],4),round(x['se'],4),x['n']) for m,x in r.items() if m in ['a','h','x']})
