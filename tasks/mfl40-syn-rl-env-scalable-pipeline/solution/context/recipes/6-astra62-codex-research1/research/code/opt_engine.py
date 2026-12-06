"""Lift a bounded integer formulation into Z3 and prove the lexicographic optimum."""
import builtins as B, itertools
import z3 as z

def _symbol(x):return isinstance(x,z.AstRef)
def _bool(b):return z.BoolVal(b) if isinstance(b,bool) else b
def _int(v):return z.If(v,1,0) if z.is_bool(v) else int(v) if isinstance(v,bool) else v
def _if(condition,t,f):
    if _symbol(condition):return z.If(condition,t(),f())
    return t() if condition else f()
def _not(value):return z.Not(value) if _symbol(value) else not value
def _all(seq):
    seq=list(seq)
    if any(s is False for s in seq):return False
    return z.And(*seq) if any(map(_symbol,seq)) else all(seq)
def _any(seq):
    seq=list(seq)
    if any(s is True for s in seq):return True
    return z.Or(*seq) if any(map(_symbol,seq)) else any(seq)
def _sum(seq,start=0):return sum((_int(v) for v in seq),start)
def _abs(x):return _if(x<0,lambda:-x,lambda:x)
def _ext(is_min,args,kw):
    if 'key' in kw:return (min if is_min else max)(*args,**kw)
    vs=list(args[0]) if len(args)==1 else list(args)
    if not vs:return kw['default']
    res=vs[0]
    for x in vs[1:]:
        c=x<res if is_min else x>res
        res=_if(c,lambda:x,lambda:res)
    return res
def _min(*a,**kw):return _ext(True,a,kw)
def _max(*a,**kw):return _ext(False,a,kw)
def _sorted(seq,**kw):
    vs=list(seq)
    if not any(map(_symbol,vs)):return sorted(vs,**kw)
    if kw.get('key'):raise ValueError('unsupported symbolic sorting key')
    for i in range(1,len(vs)):
        for j in range(i,0,-1):
            a,b=vs[j-1],vs[j]
            vs[j-1]=z.If(a<=b,a,b);vs[j]=z.If(a<=b,b,a)
    return vs[::-1] if kw.get('reverse',False) else vs
def _unique(vs):
    vs=list(vs)
    if not any(map(_symbol,vs)):return len(set(vs))
    return _sum(_all(v!=u for u in vs[:i]) for i,v in enumerate(vs))
def _in(x,seq):
    if not _symbol(x) and not any(map(_symbol,seq)):return x in seq
    return _any(x==v for v in seq)
def _at(a,i):
    if not _symbol(i):return a[i]
    if isinstance(a,dict):pairs=list(a.items())
    else:pairs=list(enumerate(a))
    if not pairs:raise ValueError('empty lookup')
    if not isinstance(a,dict):i=z.If(i<0,i+len(a),i)
    ret=pairs[-1][1]
    for k,val in reversed(pairs[:-1]):ret=z.If(i==k,val,ret)
    return ret
def _div(a,b):return a/b if _symbol(a) or _symbol(b) else a//b

def optimize(job, verify=False, timeout=0):
    import formulation as f
    b=list(f.bounds(job));v=[z.Int('v'+str(i)) for i in range(len(b))]
    cons=[_bool(c) for c in f.requirements(job,v)]+[c for (lo,hi),t in zip(b,v) for c in (lo<=t,t<=hi)]
    costs=[_int(x) for x in f.objectives(job,v)]
    costs=[z.IntVal(x) if isinstance(x,int) else x for x in costs]
    opt=z.Optimize()
    if timeout:opt.set(timeout=timeout)
    opt.add(*cons);hs=[opt.minimize(c) for c in costs]
    status=opt.check()
    if status!=z.sat:raise ValueError('feasibility/optimum: '+str(status))
    md=opt.model()
    plan=[md.eval(t,model_completion=True).as_long() for t in v]
    score=[md.eval(c,model_completion=True).as_long() for c in costs]
    if verify:
        for h,c in zip(hs,score):
            if str(opt.lower(h))!=str(c) or str(opt.upper(h))!=str(c):raise ValueError('unclosed optimum bound')
        pr=z.Solver()
        if timeout:pr.set(timeout=timeout)
        better=[z.And(*[costs[j]==score[j] for j in range(i)],costs[i]<score[i]) for i in range(len(costs))]
        pr.add(*cons,z.Or(*better))
        if pr.check()!=z.unsat:raise ValueError('a better plan not ruled out')
    return plan,score
