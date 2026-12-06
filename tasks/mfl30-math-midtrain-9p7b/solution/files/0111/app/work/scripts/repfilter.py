"""Compute per-doc repetition stats (dup 10-gram token fraction) and doc length for tokenized parts."""
import numpy as np, sys, json, os
from multiprocessing import Pool
N=10
def dupfrac(d):
    n=len(d)-N+1
    if n<=20: return 0.0
    d=d.astype(np.uint64)
    h=np.zeros(n,dtype=np.uint64)
    for k in range(N):
        h=h*np.uint64(1000003)+d[k:k+n]
    u=np.unique(h).size
    return 1.0-u/n
def stats(name):
    tok=np.memmap(f'/app/work/tok/{name}.bin',dtype=np.uint32,mode='r'); idx=np.load(f'/app/work/tok/{name}.idx.npy')
    L=np.diff(idx); df=np.zeros(len(L),dtype=np.float32)
    for i in range(len(L)):
        df[i]=dupfrac(np.asarray(tok[idx[i]+1:idx[i+1]-1]))
    np.save(f'/app/work/tok/{name}.dup.npy', df)
    w=L/L.sum()
    out={'name':name,'docs':len(L),'maxlen':int(L.max()),'n_ge16000':int((L>=16000).sum()),
         **{f'tokfrac_dup>{t}':float((w*(df>t)).sum()) for t in (0.2,0.3,0.5)},
         **{f'docfrac_dup>{t}':float((df>t).mean()) for t in (0.2,0.3,0.5)}}
    return out
if __name__=='__main__':
    names=sys.argv[1:]
    with Pool(len(names)) as p:
        for r in p.imap_unordered(stats, names): print(json.dumps(r), flush=True)
