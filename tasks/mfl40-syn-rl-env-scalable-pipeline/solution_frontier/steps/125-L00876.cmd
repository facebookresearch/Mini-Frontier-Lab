cat > /tmp/lab/desugar.py <<'PY'
"""Normalize a small set of common Python idioms before lowering; transformations are checked by executing
the resulting native artifact against the *original* public Python on independent input cases."""
import ast,copy,textwrap,builtins
N=lambda s:ast.Name(id=s,ctx=ast.Load())
C=ast.Constant
def call(n,*args):return ast.Call(func=N(n),args=list(args),keywords=[])
def set_(n,v):return ast.Assign(targets=[copy.deepcopy(n)],value=v)
def expr(s):return ast.parse(s,mode='eval').body
class Breaks(ast.NodeTransformer):
 def __init__(self,name):self.name=name
 def visit_Break(self,n):return [set_(N(self.name),C(False)),n]
 def visit_For(self,n):return n
 def visit_While(self,n):return n
 def visit_FunctionDef(self,n):return n
class Norm(ast.NodeTransformer):
 def __init__(self):self.num=0;self.sets=set()
 def temp(self):
  self.num+=1;return 'lower_aux_'+str(self.num)
 def visit_FunctionDef(self,n):
  self.sets={t.id for x in ast.walk(n) if isinstance(x,ast.Assign) and (isinstance(x.value,(ast.Set,ast.SetComp)) or isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Name) and x.value.func.id=='set') for t in x.targets if isinstance(t,ast.Name)}
  return self.generic_visit(n)
 def visit_AnnAssign(self,n):
  if n.value is None:return ast.Pass()
  return self.visit_Assign(set_(n.target,n.value))
 def pop(self,target,c):
  if not isinstance(c,ast.Call) or not isinstance(c.func,ast.Attribute) or c.func.attr!='pop':return
  v=c.func.value
  # Indexed dict.pop(k, default) is a different operation, lower only unambiguous sequence forms.
  if len(c.args)>1 or c.args and not isinstance(c.args[0],(ast.Constant,ast.UnaryOp,ast.Name)):return
  idx=c.args[0] if c.args else C(-1)
  if isinstance(idx,ast.Constant) and not isinstance(idx.value,int):return
  name=self.temp();ix=N(name)
  b=[set_(ix,idx),ast.If(test=ast.Compare(left=ix,ops=[ast.Lt()],comparators=[C(0)]),body=[set_(ix,ast.BinOp(left=call('len',copy.deepcopy(v)),op=ast.Add(),right=ix))],orelse=[])]
  if target is not None:b.append(set_(target,ast.Subscript(value=copy.deepcopy(v),slice=ix)))
  left=ast.Subscript(value=copy.deepcopy(v),slice=ast.Slice(upper=ix));right=ast.Subscript(value=copy.deepcopy(v),slice=ast.Slice(lower=ast.BinOp(left=ix,op=ast.Add(),right=C(1))))
  b.append(set_(v,ast.BinOp(left=left,op=ast.Add(),right=right)));return b
 def visit_Assign(self,n):
  if len(n.targets)==1:
   out=self.pop(n.targets[0],n.value)
   if out:return [self.generic_visit(x) for x in out]
  return self.generic_visit(n)
 def visit_Expr(self,n):
  c=n.value
  o=self.pop(None,c)
  if o:return [self.generic_visit(x) for x in o]
  if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute):
   f=c.func.attr;t=c.func.value
   if f=='sort':
    return set_(t,ast.Call(func=N('sorted'),args=[copy.deepcopy(t)],keywords=c.keywords))
   if f=='reverse':return set_(t,call('list',call('reversed',copy.deepcopy(t))))
   if f=='add' and len(c.args)==1:
    val=self.visit(c.args[0]);return ast.If(test=ast.Compare(left=val,ops=[ast.NotIn()],comparators=[copy.deepcopy(t)]),body=[ast.Expr(value=ast.Call(func=ast.Attribute(value=t,attr='append'),args=[copy.deepcopy(val)],keywords=[]))],orelse=[])
   if f=='discard' and len(c.args)==1:
    v=self.temp();return set_(t,ast.ListComp(elt=N(v),generators=[ast.comprehension(target=N(v),iter=copy.deepcopy(t),ifs=[ast.Compare(left=N(v),ops=[ast.NotEq()],comparators=[self.visit(c.args[0])])],is_async=0)]))
   if f=='insert' and len(c.args)==2:
    i,val=c.args;idx=N(self.temp());return [set_(idx,i),set_(idx,ast.IfExp(test=ast.Compare(left=idx,ops=[ast.Lt()],comparators=[C(0)]),body=call('max',C(0),ast.BinOp(left=call('len',copy.deepcopy(t)),op=ast.Add(),right=idx)),orelse=idx)),set_(t,ast.BinOp(left=ast.BinOp(left=ast.Subscript(value=copy.deepcopy(t),slice=ast.Slice(upper=idx)),op=ast.Add(),right=ast.List(elts=[val])),op=ast.Add(),right=ast.Subscript(value=copy.deepcopy(t),slice=ast.Slice(lower=idx))))]
  return self.generic_visit(n)
 def visit_Set(self,n):return call('_unique_values',ast.List(elts=[self.visit(v) for v in n.elts]))
 def visit_SetComp(self,n):return call('_unique_values',self.generic_visit(ast.ListComp(elt=n.elt,generators=n.generators)))
 def visit_Call(self,n):
  if isinstance(n.func,ast.Name) and n.func.id=='set':
   return call('_unique_values',self.visit(n.args[0])) if n.args else ast.List(elts=[])
  if isinstance(n.func,ast.Attribute) and n.func.attr in ('index',) and len(n.args)==1:return call('_index_value',self.visit(n.func.value),self.visit(n.args[0]))
  return self.generic_visit(n)
 def visit_For(self,n):
  n=self.generic_visit(n)
  if not n.orelse:return n
  v=self.temp();els=n.orelse;n.orelse=[];n.body=[y for a in n.body for y in ((b if isinstance(b,list) else [b]) if (b:=Breaks(v).visit(a)) is not None else [])];return [set_(N(v),C(True)),n,ast.If(test=N(v),body=els,orelse=[])]
 visit_While=visit_For
def lift(mod):
 top={n.name for n in mod.body if isinstance(n,ast.FunctionDef)}
 add=[]
 for f in list(mod.body):
  if not isinstance(f,ast.FunctionDef):continue
  nested=[x for x in f.body if isinstance(x,ast.FunctionDef)]
  mapping={}
  for inn in nested:
   local={a.arg for a in inn.args.args}|{x.id for x in ast.walk(inn) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}
   read={x.id for x in ast.walk(inn) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}
   outer={a.arg for a in f.args.args}|{x.id for st in f.body if not isinstance(st,ast.FunctionDef) for x in ast.walk(st) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}
   captured=sorted((read-local)&outer-set(dir(builtins))-top)
   new=f.name+'_local_'+inn.name;mapping[inn.name]=(new,captured);inn.name=new;inn.args.args.extend(ast.arg(arg=k) for k in captured)
   add.append(inn)
  for x in ast.walk(f):
   if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id in mapping:
    name,cap=mapping[x.func.id];x.func.id=name;x.args.extend([N(k) for k in cap])
  f.body=[x for x in f.body if x not in nested]
 mod.body=add+mod.body
 return mod
def normalized(src):
 m=lift(ast.parse(src))
 defs={n.name:n for n in m.body if isinstance(n,ast.FunctionDef)}
 for n in ast.walk(m):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in defs:
   f=defs[n.func.id];args=f.args.args
   if n.keywords or len(n.args)<len(args):
    kw={a.arg:a.value for a in n.keywords};ds=dict(zip([a.arg for a in args[len(args)-len(f.args.defaults):]],f.args.defaults)) if f.args.defaults else {}
    extra=[]
    for a in args[len(n.args):]:
     if a.arg in kw:extra.append(kw[a.arg])
     elif a.arg in ds:extra.append(copy.deepcopy(ds[a.arg]))
     else:break
    if len(extra)==len(args)-len(n.args):n.args+=extra;n.keywords=[]
 for f in defs.values():f.args.defaults=[]
 m=Norm().visit(m)
 names={a.func.id for a in ast.walk(m) if isinstance(a,ast.Call) and isinstance(a.func,ast.Name)}
 helper=''
 if '_unique_values' in names:helper+='''def _unique_values(seq):
    out=[]
    for v in seq:
        if v not in out:
            out.append(v)
    return out
'''
 if '_index_value' in names:helper+='''def _index_value(seq,v):
    for i in range(len(seq)):
        if seq[i]==v:
            return i
    return -1
'''
 if helper:m.body=ast.parse(helper).body+m.body
 return ast.unparse(ast.fix_missing_locations(m))
PY
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/pscompile.py');s=p.read_text()
s=s.replace('def translate(s):return Comp(s).program()',"""def translate(s):
 from desugar import normalized
 return Comp(normalized(s)).program()""")
s=s.replace("if not isinstance(t,ast.Name):self.bad(n)\n    x=self.e", "if not isinstance(t,(ast.Name,ast.Subscript)):self.bad(n)\n    x=self.e")
# Insert true stable sorting by an optional key for numeric arrays; support lexicographic tuples.
s=s.replace('/pEnum {', '''/pLess {10 dict begin /b exch def /a exch def a type /arraytype eq b type /arraytype eq and
 { /r a length b length lt def 0 1 a length b length pMin 1 sub {/i exch def a i get b i get pSeqEq not {/r a i get b i get pLess def exit} if} for r}
 {a b lt} ifelse end} def
/pKeySort {12 dict begin /rev exch def /kf exch def /src exch def /a src length array def /keys src length array def
  0 1 src length 1 sub {/i exch def /item src i get def /k item kf def /j i def
  {j 0 le {exit} if rev {keys j 1 sub get k pLess}{k keys j 1 sub get pLess} ifelse not {exit} if
    a j a j 1 sub get put keys j keys j 1 sub get put /j j 1 sub def} loop
  a j item put keys j k put} for a end} def
/pEnum {''')
s=s.replace("if not isinstance(n.func,ast.Name) or n.keywords:self.bad(n)", """if isinstance(n.func,ast.Name) and n.func.id in ('sorted','min','max') and n.keywords:
    f=n.func.id;k=next((v.value for v in n.keywords if v.arg=='key'),None)
    rev=next((bool(ast.literal_eval(v.value)) for v in n.keywords if v.arg=='reverse'),False)
    if k is None: keyproc='{}'
    elif isinstance(k,ast.Lambda):keyproc='{16 dict begin /'+self.name(k.args.args[0].arg)+' exch def '+self.e(k.body)+' end}'
    else:self.bad(n)
    return self.e(n.args[0])+' '+keyproc+' '+('true' if rev or f=='max' else 'false')+' pKeySort'+(' 0 get' if f!='sorted' else '')
   if not isinstance(n.func,ast.Name) or n.keywords:self.bad(n)""")
p.write_text(s)
for m,cls in [('jqcompile','JQ'),('sqlcompile','SQL')]:
 p=Path('/tmp/lab')/(m+'.py');s=p.read_text();s=s.replace('return '+cls+'(src).program()','from desugar import normalized;return '+cls+'(normalized(src)).program()').replace('return '+cls+'(s).program()','from desugar import normalized;return '+cls+'(normalized(s)).program()');p.write_text(s)
# Include the normalization helper when the SQLVM reference regenerates the native query in the task.
p=Path('/tmp/lab/sqlvm_lane.py');s=p.read_text().replace("write(d/'solution/lower.py'", "write(d/'solution/desugar.py',(R/'desugar.py').read_text())\n   write(d/'solution/lower.py'");p.write_text(s)
PY
cd /tmp/lab && python3 -m py_compile desugar.py pscompile.py jqcompile.py sqlcompile.py sqlvm_lane.py
pkill -TERM -f '^python3 -u sqlvm_lane.py' || true
cd /tmp/lab && python3 -u sqlvm_lane.py >> logs/sqlvm 2>&1