"""Exhaustively enumerate the block verifier on small conditional distributions.

No sampling tolerance: every probability is a rational number. In particular
this checks the continuation *after* a correction when a new block is needed.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

def check(mode,K,N,feedback=False):
    A=3
    def law(weights):
        s=sum(weights)
        return tuple(F(x,s) for x in weights)
    def sig(history):
        n=17+mode*379
        for t in history:n=(65599*n+t+1)%1000003
        return n
    def p(h):
        r=sig(h)
        return law((1+(r%17),0 if mode%2 and r%3 else 2+(r//3)%19,1+(r//7)%13))
    def q(root,path,state):
        r=sig(root+path)+18*len(path)+state*(13+len(path))
        # Delta proposals, missing support, exact matching distributions,
        # and distinct conditional laws at a new block boundary.
        if mode==0:return p(root+path)
        if mode==1:return law(tuple(int(j==r%A) for j in range(A)))
        return law((2+(r//5)%19,1+(r//3)%23,0 if mode%2 else 1+r%11))
    @lru_cache(None)
    def block(root,state):
        k=1+(state+len(root))%K if feedback else K
        out=defaultdict(F)
        for path in product(range(A),repeat=k):
            qpath=F(1);beta=F(1);keeps=[];corrections=[]
            for j,y in enumerate(path):
                t=p(root+path[:j]);s=q(root,path[:j],state);qpath*=s[y]
                if not qpath:break
                pos=tuple(max(0,beta*x-u) for x,u in zip(t,s))
                neg=sum(max(0,u-beta*x) for x,u in zip(t,s))
                alpha=sum(pos)/neg if neg else beta
                assert 0<=alpha<=beta<=1
                keeps.append(alpha);corrections.append(law(pos) if sum(pos) else None)
                beta=min(1,beta*t[y]/s[y])
            if not qpath:continue
            keeps.append(beta);corrections.append(p(root+path))
            failed=F(1)
            for j in range(k,-1,-1):
                mass=qpath*failed*keeps[j]
                if mass:
                    assert corrections[j] is not None
                    for y,x in enumerate(corrections[j]):
                        # Retain a summary of the discarded suffix. It can
                        # affect both q and the horizon at the next boundary.
                        old=(state+sig(path[j:])+3*j+y)%5 if feedback else 0
                        out[(path[:j]+(y,),old)]+=mass*x
                failed*=1-keeps[j]
        assert sum(out.values())==1
        return out
    @lru_cache(None)
    def stream(h,state):
        out=defaultdict(F)
        for (ys,old),w in block(h,state).items():
            if not w:continue
            g=h+ys
            if len(g)>=N:out[g[:N]]+=w
            else:
                for u,c in stream(g,old).items():out[u]+=w*c
        return out
    obs=stream((),0)
    for h in product(range(A),repeat=N):
        want=F(1)
        for i,y in enumerate(h):want*=p(h[:i])[y]
        assert obs[h]==want,(mode,K,N,h,obs[h],want)
    return len(obs)

if __name__=='__main__':
    n=sum(check(mode,k,4) for mode in range(6) for k in (1,2,3))
    print(n,'conditional four-token probabilities exactly equal (rational arithmetic)')

    f=sum(check(mode,3,5,True) for mode in range(2,6))
    print(f,'five-token target probabilities exactly equal with proposal memory of rejections and changing horizon')
