"""Execute a bounded integer readback expression on solver terms and solve its observations."""
import ast,sys,json,time,operator
from pathlib import Path
import z3 as Z
B=2**60
def sym(v):return isinstance(v,Z.ExprRef)
def truth(c):return c if Z.is_bool(c) else c!=0 if sym(c) else bool(c)
def numeric(c):return Z.If(c,1,0) if Z.is_bool(c) else int(c) if isinstance(c,bool) else c
def choose(c,y,n):
    c=truth(c)
    if not sym(c):return y if c else n
    if isinstance(y,list) or isinstance(n,list):
        if not isinstance(y,list):y=[0]*len(n)
        if not isinstance(n,list):n=[0]*len(y)
        if len(y)!=len(n):raise ValueError('shape-changing symbolic branch')
        return [choose(c,a,b) for a,b in zip(y,n)]
    if y is n:return y
    return Z.If(c,y,n)
def conjunction(xs):
    xs=[truth(x) for x in xs]
    if any(v is False for v in xs):return False
    v=[x for x in xs if x is not True]
    return Z.And(*v) if any(map(sym,v)) else all(v)
def disjunction(xs):
    xs=[truth(x) for x in xs]
    if any(v is True for v in xs):return True
    v=[x for x in xs if x is not False]
    return Z.Or(*v) if any(map(sym,v)) else any(v)
def clone(e):return {k:(list(v) if isinstance(v,list) else v) for k,v in e.items()}
def merge(c,a,b):return {k:choose(c,a.get(k,0),b.get(k,0)) for k in (a.keys()|b.keys())}
def at(a,i):
    if not sym(i):
        return a[i] if -len(a)<=i<len(a) else 0
    out=0
    for k in range(len(a)):out=choose(Z.Or(i==k,i==k-len(a)),a[k],out)
    return out
class Model:
    def __init__(self,src,clamp=False):
        self.fn=next(f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name=='measure');self.clamp=clamp
    def amount(self,v):
        if not sym(v):return min(B,max(-B,v))
        return choose(v>B,B,choose(v< -B,-B,v)) if self.clamp else v
    def calc(self,a,op,b):
        a,b=numeric(a),numeric(b)
        if isinstance(op,ast.Add):return self.amount(a+b)
        if isinstance(op,ast.Sub):return self.amount(a-b)
        if isinstance(op,ast.Mult):return self.amount(a*b)
        if isinstance(op,(ast.FloorDiv,ast.Mod)):
            if not sym(b) and not b:return 0
            q=(a/b if sym(a) or sym(b) else a//b)
            if sym(b):q=choose(b==0,0,choose(b>0,q,(-a)/(-b)))
            elif b<0 and sym(a):q=(-a)/(-b)
            return q if isinstance(op,ast.FloorDiv) else (choose(b==0,0,a-b*q) if sym(b) else a-b*q)
        if isinstance(op,(ast.LShift,ast.RShift)):
            if sym(b):raise ValueError('symbolic shift width')
            if b<0:return 0
            if isinstance(op,ast.LShift):return self.amount(a*(1<<min(61,b)))
            return (a/(1<<min(61,b)) if sym(a) else a//(1<<min(61,b)))
        if type(op) in (ast.BitAnd,ast.BitOr,ast.BitXor):
            f={ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}[type(op)]
            if not sym(a) and not sym(b):return f(a,b)
            v=f(Z.Int2BV(a,64) if sym(a) else Z.BitVecVal(a,64),Z.Int2BV(b,64) if sym(b) else Z.BitVecVal(b,64))
            return Z.BV2Int(v,is_signed=True)
        raise ValueError(type(op).__name__)
    def e(self,k,s):
        if isinstance(k,ast.Constant):return k.value
        if isinstance(k,(ast.List,ast.Tuple)):return [self.e(v,s) for v in k.elts]
        if isinstance(k,ast.Subscript) and isinstance(k.slice,ast.Slice):
            sl=k.slice;return self.e(k.value,s)[slice(*(self.e(v,s) if v else None for v in (sl.lower,sl.upper,sl.step)))]
        if isinstance(k,ast.Name):return s[k.id]
        if isinstance(k,ast.Subscript):return at(self.e(k.value,s),self.e(k.slice,s))
        if isinstance(k,ast.BinOp):
            if isinstance(k.left,ast.List) and len(k.left.elts)==1 and ast.literal_eval(k.left.elts[0])==0:
                return [0]*min(1024,max(0,self.e(k.right,s)))
            return self.calc(self.e(k.left,s),k.op,self.e(k.right,s))
        if isinstance(k,ast.UnaryOp):
            a=self.e(k.operand,s)
            if isinstance(k.op,ast.Not):return Z.Not(truth(a)) if sym(a) else not a
            return -a if isinstance(k.op,ast.USub) else ~a if isinstance(k.op,ast.Invert) else a
        if isinstance(k,ast.BoolOp):
            a=[self.e(v,s) for v in k.values];return conjunction(a) if isinstance(k.op,ast.And) else disjunction(a)
        if isinstance(k,ast.Compare):
            vals=[self.e(k.left,s),*[self.e(v,s) for v in k.comparators]]
            return conjunction([{ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,ast.Eq:operator.eq,ast.NotEq:operator.ne}[type(o)](vals[i],vals[i+1]) for i,o in enumerate(k.ops)])
        if isinstance(k,ast.IfExp):return choose(self.e(k.test,s),self.e(k.body,s),self.e(k.orelse,s))
        if isinstance(k,ast.Call):
            f=k.func.id;a=[self.e(v,s) for v in k.args]
            if f in ('choose','ite','select'):return choose(*a)
            if f=='len':return len(a[0])
            if f=='zeros':return [0]*min(1024,max(0,a[0]))
            if f=='abs':return choose(a[0]<0,-a[0],a[0])
            if f=='int':return numeric(a[0])
            if f=='bool':return truth(a[0])
            if f=='range':return range(*a)
            if f in ('min','max'):
                out=a[0]
                for v in a[1:]:out=choose(out<v if f=='min' else out>v,out,v)
                return out
        raise ValueError(ast.unparse(k))
    def assign(self,t,v,s):
        if isinstance(t,ast.Name):s[t.id]=v;return
        a=s[t.value.id];i=self.e(t.slice,s)
        if sym(i):s[t.value.id]=[choose(Z.Or(i==j,i==j-len(a)),v,k) for j,k in enumerate(a)]
        elif -len(a)<=i<len(a):a[i]=v
    def block(self,ss,s):
        for n in ss:
            done=s['_done']
            if done is True:break
            u=clone(s) if sym(done) else s
            if isinstance(n,(ast.Assign,ast.AnnAssign)):
                if n.value is not None:self.assign(n.targets[0] if isinstance(n,ast.Assign) else n.target,self.e(n.value,u),u)
            elif isinstance(n,ast.AugAssign):self.assign(n.target,self.calc(self.e(n.target,u),n.op,self.e(n.value,u)),u)
            elif isinstance(n,ast.If):
                cond=self.e(n.test,u)
                if sym(cond):u=merge(cond,self.block(n.body,clone(u)),self.block(n.orelse,clone(u)))
                else:u=self.block(n.body if cond else n.orelse,u)
            elif isinstance(n,ast.For):
                for i in self.e(n.iter,u):u[n.target.id]=i;u=self.block(n.body,u)
            elif isinstance(n,ast.Return):u['_result']=self.e(n.value,u);u['_done']=True
            elif isinstance(n,(ast.Pass,ast.Expr)):pass
            else:raise ValueError(ast.unparse(n)[:120])
            s=merge(done,s,u) if sym(done) else u
        return s
    def measure(self,x,q,c):
        names=[a.arg for a in self.fn.args.args];s=dict(zip(names,[x,q,c]));s.update(_done=False,_result=0);return self.block(self.fn.body,s)['_result']
def recover(job,source,check):
    for exact_clamp in (False,True):
        forward=Model(source,exact_clamp);solver=Z.Solver()
        x=[Z.Int('setting_'+str(i)) for i in range(len(job['bounds']))]
        for v,(lo,hi) in zip(x,job['bounds']):solver.add(v>=lo,v<=hi)
        for row in job['observations']:
            expr=forward.measure(x,row['probe'],job['config']);solver.add(Z.simplify(expr==row['reading']) if sym(expr) else expr==row['reading'])
        if solver.check()==Z.sat:
            m=solver.model();out=[m.eval(v,model_completion=True).as_long() for v in x]
            if check(job,out):return out
    raise ValueError('no matching settings')
