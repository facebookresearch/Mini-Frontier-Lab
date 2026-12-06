"""Exact bucket elimination in a small ranked-cost/count semiring."""
import itertools,math,collections
def canon(hist,mode,k):
    if mode=='levels':return dict(sorted(hist.items())[:k])
    best=None;out={}
    for pair,n in sorted(hist.items()):
        if best is None or pair[1]<best:
            out[pair]=n;best=pair[1]
    return out
def merge_costs(a,b,mode,k):
    if len(a)==1 and len(b)==1:
        (x,n),=a.items();(y,p),=b.items()
        return {(x[0]+y[0],x[1]+y[1]):n*p}
    out={}
    for (i,j),n in a.items():
        for (u,v),count in b.items():
            pair=i+u,j+v;out[pair]=out.get(pair,0)+n*count
    return canon(out,mode,k)
def tables(job,m):
    dom=[tuple(d) for d in m.domains(job)];out=[]
    if any(not d or len(set(d))!=len(d) or any(type(v)!=int for v in d) for d in dom):raise ValueError('invalid domain')
    for inds,tag,payload in m.terms(job):
        inds=tuple(inds);scope=tuple(sorted(set(inds)))
        if any(type(j)!=int or not 0<=j<len(dom) for j in inds) or len(scope)>5:raise ValueError('bad term scope')
        idx=[scope.index(i) for i in inds];tab={}
        for vals in itertools.product(*(dom[j] for j in scope)):
            c=m.contribution(job,tag,payload,[vals[j] for j in idx])
            if c is not None:
                c=tuple(c)
                if len(c)!=2 or any(type(v)!=int for v in c):raise ValueError('cost is not an integer pair')
                tab[vals]={c:1}
        out.append((scope,tab))
    return dom,out
def solve_pre(base,pins,mode,k,reverse=False,cap=None):
    dom=[list(v) for v in base[0]];fs=list(base[1]);n=len(dom)
    for idx,value in pins:
        if value not in dom[idx]:return []
        dom[idx]=[value]
    todo=set(range(n));budget=0
    while todo:
        def bucket(j):
            ids=[f for f in fs if j in f[0]]
            hood=tuple(sorted({u for scope,_ in ids for u in scope if u!=j}))
            return math.prod(len(dom[u]) for u in hood),len(hood),-j if reverse else j,j,hood,ids
        _,_,_,j,hood,part=min((bucket(j) for j in todo),key=lambda x:x[:3]);todo.remove(j)
        names=(j,)+hood
        budget+=math.prod(len(dom[t]) for t in names)
        if cap and budget>cap:raise ValueError('elimination workload too large')
        nfs=[f for f in fs if j not in f[0]]
        views=[([names.index(u) for u in sc],tab) for sc,tab in part]
        out={}
        for tail in itertools.product(*(dom[u] for u in hood)):
            hist={}
            for val in dom[j]:
                key=(val,)+tail;h={(0,0):1}
                for pos,table in views:
                    t=table.get(tuple(key[p] for p in pos))
                    if not t:break
                    h=merge_costs(h,t,mode,k)
                else:
                    for pair,count in h.items():hist[pair]=hist.get(pair,0)+count
            if hist:out[tail]=canon(hist,mode,k)
        nfs.append((hood,out));fs=nfs
    result={(0,0):1}
    for scope,tab in fs:
        if scope:raise AssertionError('nonconstant final bucket')
        if () not in tab:return []
        result=merge_costs(result,tab[()],mode,k)
    return [[*v,result[v]] for v in sorted(result)]
def solve(data,mode,m):
    pre=tables(data['job'],m)
    return [solve_pre(pre,q,mode,data.get('k',1)) for q in data['queries']]
