"""Select resident suffixes of norm operands and MLP products under the round
memory cap. Retaining one more product never lowers either peak. As the norm
suffix shrinks, the longest feasible MLP suffix can only grow. This visits
O(layers) candidate pairs for each attention choice instead of all pairs."""
import numpy as np
from numba import njit

@njit(cache=False)
def _fits(s,m,a,rows,n,cb,mb,ab,is_attn,released,entry,live,shards,after,fwbase,limit):
    partial=0.
    for i in range(len(rows)):
        gate=rows[i]*mb if i>=m else 0
        extra=n[i]*cb-released[i]
        if i>=s:extra+=rows[i]*cb
        extra+=gate
        if a and is_attn[i]:extra+=rows[i]*ab
        partial+=extra
        if entry+partial+live[i]+shards[i]+after[i]-gate>limit:return False
    return partial+fwbase<=limit

@njit(cache=False)
def _select(rows,n,cb,mb,ab,is_attn,rs,world,base,head,live,fwd,limit,width,pairs,rel):
    L=len(rows);suf=np.zeros(L+1,np.int64)
    entry=base+2*(np.max(rs)//2)+np.max(n)*width*4
    shards=np.empty(L,np.int64);after=np.empty(L,np.int64)
    fwbase=max(entry+fwd,base+np.max(rs)//2+head)
    gs=0;att=0
    for i in range(L-1,-1,-1):
        after[i]=rs[i+1] if i+1<L else 0
        gs+=after[i]//world
        shards[i]=gs
        suf[i]=suf[i+1]+rows[i]
        att+=int(is_attn[i])
    best=-np.inf;bs=L;bm=L;ba=False
    for a in range(2):
        m=L
        for s in range(L+1):
            if m==L and not _fits(s,m,a,rows,n,cb,mb,ab,is_attn,rel,entry,live,shards,after,fwbase,limit):continue
            while m>0 and _fits(s,m-1,a,rows,n,cb,mb,ab,is_attn,rel,entry,live,shards,after,fwbase,limit):m-=1
            score=suf[s]*1.26+suf[m]*6.
            if a:score+=att*(rows[0]+2.*pairs/width)
            if score>best:bs=s;bm=m;ba=bool(a);best=score
    return bs,bm,ba,best

def choose(rows,n,cb,mb,ab,is_attn,rs,world,base,head,live,fwd,limit,width,pairs,released=0):
    released=np.array(np.broadcast_to(released,rows.shape),dtype=np.int64,copy=True)
    return _select(rows,n,cb,mb,ab,is_attn,rs,world,base,head,live,fwd,limit,width,pairs,released)

def warmup():
    rows=np.ones(32,np.int64);n=rows.astype(np.float64)
    choose(rows,n,8192,32768,8200,np.zeros(32,np.bool_),rows,8,1000,2000,rows,1000,1000000,4096,100)
