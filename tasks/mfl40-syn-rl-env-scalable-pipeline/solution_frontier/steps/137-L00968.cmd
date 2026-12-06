cat > /tmp/lab/synthc.py <<'PY'
"""Generate the published, readable native readback routine from a bounded integer model."""
import ast,re,textwrap
HEAD=r'''/* Device readback ABI. All values are signed integers. Arithmetic saturates at
 * +/- 2^60; floor division and modulo agree with mathematical floor division.
 * Reads outside a vector yield zero. These conventions make the routine total
 * on integer vectors; deployed profiles use the meaningful ranges in the job. */
#include <stdint.h>
#include <stddef.h>
typedef int64_t word;
static const word bound = (INT64_C(1) << 60);
static word clamp128(__int128 a) { return a>bound ? bound : a < -bound ? -bound : (word)a; }
static word plus(word a,word b){return clamp128((__int128)a+b);}
static word minus(word a,word b){return clamp128((__int128)a-b);}
static word times(word a,word b){return clamp128((__int128)a*b);}
static word fdivi(word a,word b){if(!b)return 0;word q=a/b,r=a%b;return q-((r!=0)&&((a<0)!=(b<0)));}
static word frem(word a,word b){return !b?0:a-b*fdivi(a,b);}
static word smaller(word a,word b){return a<b?a:b;}
static word larger(word a,word b){return a>b?a:b;}
static word magnitude(word x){return x<0?-x:x;}
static word slot(const word *a,word n,word i){if(i<0)i+=n;return i>=0&&i<n?a[i]:0;}
static void store_slot(word*a,word n,word i,word x){if(i<0)i+=n;if(i>=0&&i<n)a[i]=x;}
static word bounded_length(word n){return larger(0,smaller(1024,n));}
'''
class Emit:
 def __init__(self,s):
  tree=ast.parse(s);self.fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='measure')
  if [x for x in tree.body if isinstance(x,ast.FunctionDef) and x!=self.fn]:raise ValueError('supply a single measure function; inline helpers')
  p=[x.arg for x in self.fn.args.args];assert len(p)==3;self.params=dict(zip(p,['settings','probe','config']))
  self.arrays=set(self.params)
  for n in ast.walk(self.fn):
   if isinstance(n,(ast.Assign,ast.AnnAssign)) and self.iszeros(n.value):
    target=n.targets[0] if isinstance(n,ast.Assign) else n.target
    if not isinstance(target,ast.Name):raise ValueError('local arrays require named storage')
    self.arrays.add(target.id)
 def iszeros(self,x):
  return isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='zeros' or isinstance(x,ast.BinOp) and isinstance(x.op,ast.Mult) and isinstance(x.left,ast.List) and len(x.left.elts)==1 and isinstance(x.left.elts[0],ast.Constant) and x.left.elts[0].value==0
 def bad(self,n):raise ValueError('native forward syntax: '+ast.unparse(n)[:140])
 def var(self,n):return self.params.get(n,'w_'+n)
 def e(self,n):
  if isinstance(n,ast.Constant) and type(n.value) in (int,bool):
   assert abs(n.value)<=2**58;return str(int(n.value))
  if isinstance(n,ast.Name):return self.var(n.id)
  if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name):
   a=self.var(n.value.id);return 'slot('+a+', n_'+a+', '+self.e(n.slice)+')'
  if isinstance(n,ast.BinOp):return self.b(self.e(n.left),n.op,self.e(n.right))
  if isinstance(n,ast.UnaryOp):return '('+{ast.USub:'-',ast.UAdd:'+',ast.Not:'!',ast.Invert:'~'}[type(n.op)]+self.e(n.operand)+')'
  if isinstance(n,ast.BoolOp):return '('+(' && ' if isinstance(n.op,ast.And) else ' || ').join(self.e(x) for x in n.values)+')'
  if isinstance(n,ast.IfExp):return '('+self.e(n.test)+' ? '+self.e(n.body)+' : '+self.e(n.orelse)+')'
  if isinstance(n,ast.Compare):
   a=[n.left,*n.comparators];ops={ast.Eq:'==',ast.NotEq:'!=',ast.Lt:'<',ast.LtE:'<=',ast.Gt:'>',ast.GtE:'>='}
   return '('+' && '.join('('+self.e(a[i])+' '+ops[type(o)]+' '+self.e(a[i+1])+')' for i,o in enumerate(n.ops))+')'
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name):
   f=n.func.id
   if f=='len' and isinstance(n.args[0],ast.Name):return 'n_'+self.var(n.args[0].id)
   a=[self.e(x) for x in n.args]
   if f in ('choose','ite','select') and len(a)==3:return '('+a[0]+' ? '+a[1]+' : '+a[2]+')'
   if f in ('abs','int','bool'):return ('magnitude('+a[0]+')' if f=='abs' else '!!('+a[0]+')' if f=='bool' else '('+a[0]+')')
   if f in ('min','max'):
    assert len(a)>=2;z=a[0]
    for v in a[1:]:z=('smaller' if f=='min' else 'larger')+'('+z+', '+v+')'
    return z
  self.bad(n)
 def b(self,a,o,b):
  f={ast.Add:'plus',ast.Sub:'minus',ast.Mult:'times',ast.FloorDiv:'fdivi',ast.Mod:'frem'}.get(type(o))
  if f:return f+'('+a+', '+b+')'
  if type(o) in (ast.BitAnd,ast.BitOr,ast.BitXor):return '('+a+' '+{ast.BitAnd:'&',ast.BitOr:'|',ast.BitXor:'^'}[type(o)]+' '+b+')'
  self.bad(o)
 def assign(self,t,v):
  if isinstance(t,ast.Name):return self.var(t.id)+' = '+v+';'
  if isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id not in self.params:
   a=self.var(t.value.id);return 'store_slot('+a+', n_'+a+', '+self.e(t.slice)+', '+v+');'
  self.bad(t)
 def block(self,ss,ind='    '):
  out=[]
  for n in ss:
   if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant):continue
   if isinstance(n,(ast.Assign,ast.AnnAssign)):
    t=n.targets[0] if isinstance(n,ast.Assign) else n.target
    if isinstance(n,ast.Assign) and len(n.targets)!=1:self.bad(n)
    if n.value is None:continue
    if self.iszeros(n.value):
     size=n.value.args[0] if isinstance(n.value,ast.Call) else n.value.right
     a=self.var(t.id);line='n_'+a+' = bounded_length('+self.e(size)+');\n'+ind+'for (word j=0;j<n_'+a+';++j) '+a+'[j]=0;'
    else:line=self.assign(t,self.e(n.value))
   elif isinstance(n,ast.AugAssign):line=self.assign(n.target,self.b(self.e(n.target),n.op,self.e(n.value)))
   elif isinstance(n,ast.If):line='if ('+self.e(n.test)+') {\n'+self.block(n.body,ind+'    ')+'\n'+ind+'}'+(' else {\n'+self.block(n.orelse,ind+'    ')+'\n'+ind+'}' if n.orelse else '')
   elif isinstance(n,ast.For):
    if n.orelse or not isinstance(n.iter,ast.Call) or n.iter.func.id!='range' or not isinstance(n.target,ast.Name):self.bad(n)
    a=[self.e(k) for k in n.iter.args];lo,hi,step=('0',a[0],'1') if len(a)==1 else (a[0],a[1],a[2] if len(a)>2 else '1');i=self.var(n.target.id)
    line='{ word start='+lo+', finish='+hi+', stride='+step+';\n'+ind+'  for ('+i+'=start; stride>0?'+i+'<finish:(stride<0&&'+i+'>finish); '+i+'+=stride) {\n'+self.block(n.body,ind+'    ')+'\n'+ind+'  }\n'+ind+'}'
   elif isinstance(n,ast.Return):line='return '+self.e(n.value)+';'
   elif isinstance(n,ast.Pass):continue
   else:self.bad(n)
   out.append(ind+line)
  return '\n'.join(out)
 def program(self):
  vars={x.id for x in ast.walk(self.fn) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}-self.arrays
  head=HEAD+'\nword measurement(const word *settings, word n_settings, const word *probe, word n_probe, const word *config, word n_config) {\n'
  if vars:head+='    word '+', '.join(self.var(x)+'=0' for x in sorted(vars))+';\n'
  for a in sorted(self.arrays-set(self.params)):
   v=self.var(a);head+=f'    word {v}[1024]={{0}}, n_{v}=0;\n'
  return head+self.block(self.fn.body)+'\n    return 0;\n}\n'
def translate(s):return Emit(s).program()
PY
cat > /tmp/lab/symengine.py <<'PY'
"""Execute a bounded integer readback expression on solver terms and solve its observations."""
import ast,sys,json,time,operator
from pathlib import Path
import z3 as Z
B=2**60
def sym(v):return isinstance(v,Z.ExprRef)
def choose(c,y,n):
    if not sym(c):return y if c else n
    if isinstance(y,list) or isinstance(n,list):
        if not isinstance(y,list):y=[0]*len(n)
        if not isinstance(n,list):n=[0]*len(y)
        if len(y)!=len(n):raise ValueError('shape-changing symbolic branch')
        return [choose(c,a,b) for a,b in zip(y,n)]
    if y is n:return y
    return Z.If(c,y,n)
def conjunction(xs):
    if any(v is False for v in xs):return False
    v=[x for x in xs if x is not True]
    return Z.And(*v) if any(map(sym,v)) else all(v)
def disjunction(xs):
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
        if isinstance(op,ast.Add):return self.amount(a+b)
        if isinstance(op,ast.Sub):return self.amount(a-b)
        if isinstance(op,ast.Mult):return self.amount(a*b)
        if isinstance(op,(ast.FloorDiv,ast.Mod)):
            if not sym(b) and not b:return 0
            q=(a/b if sym(a) or sym(b) else a//b)
            if sym(b):q=choose(b==0,0,choose(b>0,q,(-a)/(-b)))
            elif b<0 and sym(a):q=(-a)/(-b)
            return q if isinstance(op,ast.FloorDiv) else a-b*q
        if type(op) in (ast.BitAnd,ast.BitOr,ast.BitXor):
            f={ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}[type(op)]
            if not sym(a) and not sym(b):return f(a,b)
            v=f(Z.Int2BV(a,64) if sym(a) else Z.BitVecVal(a,64),Z.Int2BV(b,64) if sym(b) else Z.BitVecVal(b,64))
            return Z.BV2Int(v,is_signed=True)
        raise ValueError(type(op).__name__)
    def e(self,k,s):
        if isinstance(k,ast.Constant):return k.value
        if isinstance(k,ast.Name):return s[k.id]
        if isinstance(k,ast.Subscript):return at(self.e(k.value,s),self.e(k.slice,s))
        if isinstance(k,ast.BinOp):
            if isinstance(k.left,ast.List) and len(k.left.elts)==1 and ast.literal_eval(k.left.elts[0])==0:
                return [0]*min(1024,max(0,self.e(k.right,s)))
            return self.calc(self.e(k.left,s),k.op,self.e(k.right,s))
        if isinstance(k,ast.UnaryOp):
            a=self.e(k.operand,s)
            if isinstance(k.op,ast.Not):return Z.Not(a) if sym(a) else not a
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
            if f in ('int','bool'):
                return choose(a[0],1,0) if Z.is_bool(a[0]) or isinstance(a[0],bool) else (a[0] if f=='int' else a[0]!=0)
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
PY
cd /tmp/lab && python3 -m py_compile synthc.py symengine.py