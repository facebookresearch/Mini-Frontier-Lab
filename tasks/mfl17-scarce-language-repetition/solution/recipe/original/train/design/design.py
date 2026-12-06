"""Create whole-document counts and batch-exact phases with no English repeats."""
import argparse, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
ROOT = Path('/app/runs/design')
pools = {'E':'/data/pools/tok/E','S':'/data/pools/final/S','R':'/data/pools/final/R'}
batch = 524288
p=argparse.ArgumentParser()
p.add_argument('--steps', default='26600,8200,3344')
p.add_argument('--extend',action='store_true')
a=p.parse_args()
phase_steps=[int(v) for v in a.steps.split(',')]
recipe={'pools':pools,'seed':2026,'phases':[]}
if a.extend:
    recipe=json.loads((ROOT/'recipe.json').read_text())
start=len(recipe['phases'])
lengths={n:np.diff(np.load(Path(d)/'offsets.npy')) for n,d in pools.items()}
info={}
for name in ('S','R'):
    tbl=pq.read_table(Path(pools[name])/'docs.parquet', columns=['n_bytes','language_score','minhash_cluster_size'])
    n=lengths[name]
    b=tbl['n_bytes'].to_numpy()/np.maximum(1,n-1)
    lang=tbl['language_score'].to_numpy()
    cl=tbl['minhash_cluster_size'].to_numpy()
    if name=='S':
        quality=np.clip((b-2.8)/1.5,0,1)*np.clip((lang-.84)/.15,0,1)
        quality=quality*(.92+.08*np.clip(np.log2(np.maximum(cl,1))/2,0,1))
    else:
        eligible=(n>=32)&(n<=32768)&(lang>=.86)&(b>=2.25)
        quality=np.clip((b-2.4)/1.85,0,1)*np.clip((lang-.86)/.13,0,1)
        quality*=np.clip(n/100,.4,1)
    info[name]=quality
score=np.load('/data/pools/final/E_edu_score.npy').astype(np.float32)
weight=np.exp(.85*np.clip(score,0,4))
used=np.zeros(len(score),bool)
used[np.load('/data/pools/final/E_excluded.npy')]=True
for ph in recipe['phases']:
    used|=np.load(ph['counts']['E'])!=0
for j,steps in enumerate(phase_steps,start):
    rng=np.random.default_rng(30693+5953*j)
    counts={}
    for name in ('S','R'):
        q=info[name]
        if name=='S':
            expected=[5.65+.88*q,1.23+.32*q,.54+.16*q, .59+.15*q][min(j,3)]
        else:
            expected=eligible*[.70+4.35*q,.24+1.30*q,.09+.68*q, .10+.68*q][min(j,3)]
        counts[name]=(np.floor(expected)+((expected%1)>rng.random(len(q)))).astype(np.uint8)
    target=steps*batch - sum(int(c.astype('int64')@lengths[k]) for k,c in counts.items())
    # End on the exact stream input/target boundary; the last token is the final target.
    target += int(j==len(phase_steps)+start-1)
    if j==start and a.extend: target-=1
    key=(rng.exponential(1,len(score))/weight).astype('float32')
    key[used]=np.inf
    order=np.argsort(key)
    lens=lengths['E']
    seq=lens[order]
    prefix=seq.cumsum()
    n=int(np.searchsorted(prefix,target,side='right'))
    while True:
        tail=target-int(prefix[n-1]) if n else target
        if not tail: break
        loc=np.flatnonzero(seq[n:n+1000000]==tail)
        if len(loc): break
        n-=1
    c=np.zeros(len(score),np.uint8)
    c[order[:n]]=1
    if tail: c[order[n+loc[0]]]=1
    assert not np.any(c[used]) and int(lens@c.astype(np.int64))==target
    used|=c!=0
    counts['E']=c
    paths={k:str(ROOT/f'{k}_{j}.npy') for k in pools}
    for k in paths: np.save(paths[k],counts[k])
    recipe['phases'].append({'counts':paths})
    print(j, {k:int(counts[k].astype(np.int64)@lengths[k]) for k in pools},flush=True)
(ROOT/('extended.json' if a.extend else 'recipe.json')).write_text(json.dumps(recipe,indent=2))
