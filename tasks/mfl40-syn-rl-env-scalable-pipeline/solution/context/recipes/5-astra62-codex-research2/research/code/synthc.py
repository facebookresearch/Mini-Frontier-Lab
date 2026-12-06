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
static word lshiftw(word a,word b){if(b<0)return 0;if(b>60)return a>0?bound:(a<0?-bound:0);return clamp128((__int128)a*((__int128)1<<b));}
static word rshiftw(word a,word b){if(b<0)return 0;if(b>60)return a<0?-1:0;return fdivi(a,((word)1)<<b);}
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
   if isinstance(n,(ast.Assign,ast.AnnAssign)) and (self.iszeros(n.value) or isinstance(n.value,(ast.List,ast.Tuple)) or isinstance(n.value,ast.Subscript) and isinstance(n.value.slice,ast.Slice)):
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
  if isinstance(o,(ast.LShift,ast.RShift)):return ('lshiftw' if isinstance(o,ast.LShift) else 'rshiftw')+'('+a+', '+b+')'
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
    elif isinstance(n.value,(ast.List,ast.Tuple)):
     a=self.var(t.id);assert len(n.value.elts)<=1024
     line='n_'+a+' = '+str(len(n.value.elts))+'; '+ ' '.join(a+'['+str(i)+'] = '+self.e(u)+';' for i,u in enumerate(n.value.elts))
    elif isinstance(n.value,ast.Subscript) and isinstance(n.value.value,ast.Name) and isinstance(n.value.slice,ast.Slice):
     a=self.var(t.id);b=self.var(n.value.value.id);sl=n.value.slice
     if sl.step is not None and ast.literal_eval(sl.step)!=1:self.bad(n)
     l=self.e(sl.lower) if sl.lower else '0';h=self.e(sl.upper) if sl.upper else 'n_'+b
     line='{word lo='+l+', hi='+h+'; if(lo<0)lo+=n_'+b+'; if(hi<0)hi+=n_'+b+'; lo=larger(0,smaller(lo,n_'+b+')); hi=larger(0,smaller(hi,n_'+b+')); word buf[1024]; word nr=bounded_length(hi-lo); for(word z=0;z<nr;++z)buf[z]='+b+'[lo+z]; n_'+a+'=nr; for(word z=0;z<nr;++z)'+a+'[z]=buf[z];}'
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
