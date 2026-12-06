"""Compiled row-piece packing. A bin's cost is the sum over its pieces minus
the shared prefix of each pair of consecutive pieces. Only two bins' marginal
costs change when a piece moves. The search balances the maxima of the rounds."""
import numpy as np
from numba import njit

@njit(cache=False)
def _prefix(x,y,lg,rmq,R):
    if x<0 or y>=R:return 0
    k=lg[y-x]; base=k*(R+1)
    return min(rmq[base+x+1],rmq[base+y+1-(1<<k)])

@njit(cache=False)
def _cf(d,beta,kappa):
    return d*(1.-kappa)+beta*.5*d*d

@njit(cache=False)
def _refresh(b,owner,pc,pt,ac,at,cuts,lg,rmq,beta,kappa):
    P=len(owner);R=cuts[-1];left=-1;rr=0
    for p in range(P):
        if rr<=p:
            rr=p+1
            while rr<P and owner[rr]!=b:rr+=1
        right=cuts[rr]
        s=_prefix(left,cuts[p],lg,rmq,R)
        t=_prefix(cuts[p+1]-1,right,lg,rmq,R)
        u=_prefix(left,right,lg,rmq,R)
        ac[p,b]=pc[p]-_cf(s,beta,kappa)-_cf(t,beta,kappa)+_cf(u,beta,kappa)
        at[p,b]=pt[p]-s-t+u
        if owner[p]==b:left=cuts[p+1]-1

@njit(cache=False)
def _move(p,b,owner,pc,pt,ac,at,cuts,lg,rmq,beta,kappa,ld,lt,count):
    a=owner[p]
    if a>=0:
        ld[a]-=ac[p,a];lt[a]-=at[p,a];count[a]-=1
    ld[b]+=ac[p,b];lt[b]+=at[p,b];count[b]+=1;owner[p]=b
    if a>=0:_refresh(a,owner,pc,pt,ac,at,cuts,lg,rmq,beta,kappa)
    _refresh(b,owner,pc,pt,ac,at,cuts,lg,rmq,beta,kappa)

@njit(cache=False)
def _obj(ld,world):
    s=np.sort(ld)[::-1]
    return s[::world].sum(),(s*s).sum()

@njit(cache=False)
def _change(a,b,la,lb,rnd,second,t1,t2,t3,ld):
    r=rnd[a]
    if rnd[b]==r:
        delta=max(la,lb,t3[r] if second[b] else t2[r])-t1[r]
    else:delta=max(la,t2[r])-t1[r]+max(lb-t1[rnd[b]],0.)
    return delta,la*la+lb*lb-ld[a]*ld[a]-ld[b]*ld[b]

@njit(cache=False)
def search(pc,pt,cuts,lg,rmq,beta,kappa,owner,K,cap,world,waste,moves):
    P=len(owner);R=cuts[-1];ac=np.empty((P,K));at=np.empty((P,K))
    ld=np.zeros(K);lt=np.zeros(K);count=np.zeros(K,np.int64)
    for b in range(K):
        left=-1
        for p in range(P):
            if owner[p]!=b:continue
            d=_prefix(left,cuts[p],lg,rmq,R)
            ld[b]+=pc[p]-_cf(d,beta,kappa);lt[b]+=pt[p]-d
            count[b]+=1;left=cuts[p+1]-1
        _refresh(b,owner,pc,pt,ac,at,cuts,lg,rmq,beta,kappa)
    args=owner,pc,pt,ac,at,cuts,lg,rmq,beta,kappa,ld,lt,count
    if owner[0]<0:
        for p in np.argsort(-pc,kind='mergesort'):
            best=np.inf;dest=-1
            for b in range(K):
                if lt[b]!=0 and lt[b]+at[p,b]>cap:continue
                score=ld[b]+(1.+waste)*ac[p,b]
                if score<best:best,dest=score,b
            if dest<0:return np.inf,ld
            _move(p,dest,*args)
    rounds=(K+world-1)//world
    rnd=np.empty(K,np.int64);second=np.empty(K,np.bool_)
    t1=np.empty(rounds);t2=np.empty(rounds);t3=np.empty(rounds)
    tried=[]
    for it in range(moves):
        order=np.argsort(-ld,kind='mergesort')
        for j,b in enumerate(order):
            rnd[b]=j//world;second[b]=j%world==1
        for r in range(rounds):
            j=r*world;t1[r]=ld[order[j]]
            t2[r]=ld[order[j+1]] if world>1 and j+1<K else -np.inf
            t3[r]=ld[order[j+2]] if world>2 and j+2<K else -np.inf
        pick=-1;dest=-1;best=(np.inf,np.inf)
        for r in range(rounds):
            a=order[r*world]
            if count[a]<2:continue
            for p in range(P):
                if owner[p]!=a:continue
                la=ld[a]-ac[p,a]
                for b in range(K):
                    if b==a or lt[b]+at[p,b]>cap:continue
                    lb=ld[b]+ac[p,b];val=_change(a,b,la,lb,rnd,second,t1,t2,t3,ld)
                    if (val[0]<-1e-6 or (val[0]<=1e-6 and val[1]<-1e-6)) and val<best:
                        best=val;pick=p;dest=b
        if pick<0:
            sqbest=-1.e-6
            for p in range(P):
                a=owner[p];la=ld[a]-ac[p,a]
                for b in range(K):
                    lb=ld[b]+ac[p,b]
                    if a==b or lt[b]+at[p,b]>cap or lb>t1[rnd[b]]:continue
                    sq=la*la+lb*lb-ld[a]*ld[a]-ld[b]*ld[b]
                    if sq<sqbest:sqbest=sq;pick=p;dest=b
        if pick>=0:
            _move(pick,dest,*args)
            tried.clear()
            continue
        for r in range(rounds):
            a=order[r*world]
            if count[a]<2:continue
            for p in range(P):
                if owner[p]!=a:continue
                for q in range(P):
                    b=owner[q]
                    if a==b:continue
                    if (p,q) in tried:continue
                    if lt[a]-at[p,a]+at[q,a]>cap or lt[b]-at[q,b]+at[p,b]>cap:continue
                    la=ld[a]-ac[p,a]+ac[q,a];lb=ld[b]-ac[q,b]+ac[p,b]
                    val=_change(a,b,la,lb,rnd,second,t1,t2,t3,ld)
                    if (val[0]<-1e-6 or (val[0]<=1e-6 and val[1]<-1e-6)) and val<best:
                        best=val;pick=p;dest=q
        if pick<0:break
        p,q=pick,dest;a,b=owner[p],owner[q];before=_obj(ld,world)
        tokens=max(lt[a],lt[b],cap)
        _move(p,b,*args);_move(q,a,*args)
        after=_obj(ld,world)
        if max(lt[a],lt[b])<=tokens and (after[0]<before[0]-1e-6 or (after[0]<=before[0]+1e-6 and after[1]<before[1]-1e-6)):
            tried.clear()
        else:
            _move(q,b,*args);_move(p,a,*args)
            tried.append((p,q))
            if len(tried)>=3:break
    return _obj(ld,world)[0],ld

def evaluate(rows,pieces,world,cap,n_bins,splits,levels,weight,moves):
    best=None
    for s in splits:
        cut=None
        for level in [s,*[v for v in levels if v>s]]:
            nxt=np.asarray(pieces[level],np.int64)
            if cut is None:own=np.full(len(nxt)-1,-1,np.int64)
            else:
                nxt=np.union1d(cut,nxt)
                own=own[np.searchsorted(cut,nxt[:-1],side='right')-1]
            cut=nxt
            pc,pt=rows.run(cut[:-1],cut[1:])
            cost,load=search(pc,pt,cut,rows.log2,rows.table,rows.beta,rows.kappa,own,n_bins,float(cap),world,weight,moves)
            if not np.isfinite(cost):break
        else:
            if best is None or cost<best[0]:best=(cost,cut,own,load)
    if best is None:return None
    _,cut,own,load=best
    owners=np.repeat(own,np.diff(cut))
    return [np.flatnonzero(owners==b) for b in np.argsort(-load,kind='stable') if np.any(owners==b)]
