"""Independent count and ordering on pin queries with small residual domains."""
import json,itertools,collections,math,random,os,sys
from pathlib import Path
def profile(job,md,mode,seed,cap=2500):
    g=random.Random(seed);ds=[list(k) for k in md.domains(job)];n=len(ds)
    if not n or any(not v for v in ds):return []
    full=math.prod(map(len,ds));ix=g.randrange(n);outside=max(ds[ix])+1
    one=[g.choice(d) for d in ds];allpins=[[j,k] for j,k in enumerate(one)];g.shuffle(allpins)
    # Keep exactly as many unpinned positions as a real exhaustive evaluator can afford.
    keep=[];sz=1
    for j in g.sample(range(n),n):
        if sz*len(ds[j])<=cap:keep.append(j);sz*=len(ds[j])
    fixed=[z for z in allpins if z[0] not in keep];alt=next((z for z in ds[ix] if z!=one[ix]),None)
    queries=[fixed+[allpins[0],allpins[0]],allpins[:],[[ix,outside]],fixed]
    if alt is not None:queries.insert(1,[[ix,one[ix]],[ix,alt]])
    if full<=cap:queries.extend([[],[[ix,one[ix]]],[[ix,one[ix]],[ix,one[ix]]]])
    out=[]
    for k in ([1,11] if mode=='levels' else [1]):
        req={'job':job,'queries':queries}
        if mode=='levels':req['k']=k
        answers=[];tested=0
        for q in queries:
            options=[v[:] for v in ds]
            for i,v in q:options[i]=[v] if v in options[i] else []
            if math.prod(map(len,options))>cap:raise ValueError('exhaustive comparison exceeds cap')
            hist=collections.Counter()
            for v in itertools.product(*options):
                tested+=1;y=md.score(job,list(v))
                if y is not None:hist[tuple(y)]+=1
            keys=sorted(hist)
            if mode=='levels':kept=keys[:k]
            else:
                # Test the definition against *all* attainable pairs; no bucket/DP pruning.
                kept=[p for p in keys if not any(h!=p and h[0]<=p[0] and h[1]<=p[1] for h in keys)]
            answers.append([[a,b,hist[a,b]] for a,b in kept])
        out.append((req,answers,tested))
    return out
def select(source,md,mode):
    work=sorted((x['job'] for x in source),key=lambda job:math.prod(map(len,md.domains(job))))
    out=[]
    for i in sorted({0,len(work)//2,len(work)-1}):
        out+=profile(work[i],md,mode,1639+i)
    return out
if __name__=='__main__':
    import model,fixtures
    jobs=select(list(fixtures.cases(714392)),model,sys.argv[1]);print(json.dumps(jobs,separators=(',',':')))
