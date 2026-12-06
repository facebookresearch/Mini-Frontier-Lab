"""Translate the small numeric workstation language to readable device PostScript.
All helpers work on native PS arrays/integers; no external evaluator, I/O or precomputed answers."""
import ast
LIB=r"""
/pTruth {dup type /booleantype eq {} {dup type /arraytype eq {length 0 ne} {0 ne} ifelse} ifelse} bind def
/pDiv {6 dict begin /b exch def /a exch def a b idiv a b mod 0 ne a 0 lt b 0 lt xor and {1 sub} if end} bind def
/pMod {2 copy pDiv mul sub} bind def
/pGet {dup 0 lt {1 index length add} if get} bind def
/pPut {5 dict begin /val exch def /idx exch def /lst exch def lst idx dup 0 lt {lst length add} if val put end} bind def
/pCat {5 dict begin /b exch def /a exch def a length b length add array dup 0 a putinterval dup a length b putinterval end} bind def
/pAdd {1 index type /arraytype eq {pCat} {add} ifelse} bind def
/pTimes {5 dict begin /n exch def /a exch def n 0 lt {/n 0 def} if n a length mul array 0 1 n 1 sub {a length mul 1 index exch a putinterval} for end} bind def
/pMul {1 index type /arraytype eq {pTimes} {dup type /arraytype eq {exch pTimes}{mul} ifelse} ifelse} bind def
/pSum {0 exch {add} forall} bind def
/pMax {2 copy lt {exch} if pop} bind def
/pMin {2 copy gt {exch} if pop} bind def
/pRange {6 dict begin /delta exch def /stopv exch def /start exch def [start delta stopv delta 0 gt {1 sub}{1 add} ifelse {} for] end} bind def
/pSlice {9 dict begin /hi exch def /lo exch def /a exch def /n a length def
  lo null eq {/lo 0 def}{lo 0 lt {/lo n lo add def} if} ifelse
  hi null eq {/hi n def}{hi 0 lt {/hi n hi add def} if} ifelse
  /lo lo 0 pMax n pMin def /hi hi lo pMax n pMin def
  a lo hi lo sub getinterval dup length array copy end} bind def
/pSeqEq {8 dict begin /b exch def /a exch def a type /arraytype eq b type /arraytype eq and
 {a length b length ne {false} {/yes true def 0 1 a length 1 sub {/i exch def a i get b i get pSeqEq not {/yes false def exit} if} for yes} ifelse}
 {a b eq} ifelse end} def
/pContains {6 dict begin /ar exch def /v exch def /yes false def ar {v pSeqEq {/yes true def exit} if} forall yes end} def
/pRev {5 dict begin /a exch def [a length 1 sub -1 0 {a exch get} for] end} bind def
/pSort {7 dict begin dup length array copy /a exch def 1 1 a length 1 sub {/i exch def /v a i get def /j i def
 {j 0 le {exit} if a j 1 sub get v le {exit} if a j a j 1 sub get put /j j 1 sub def} loop a j v put} for a end} bind def
/pLess {10 dict begin /b exch def /a exch def a type /arraytype eq b type /arraytype eq and
 { /r a length b length lt def 0 1 a length b length pMin 1 sub {/i exch def a i get b i get pSeqEq not {/r a i get b i get pLess def exit} if} for r}
 {a b lt} ifelse end} def
/pKeySort {12 dict begin /rev exch def /kf exch def /src exch def /a src length array def /keys src length array def
  0 1 src length 1 sub {/i exch def /item src i get def /k item kf def /j i def
  {j 0 le {exit} if rev {keys j 1 sub get k pLess}{k keys j 1 sub get pLess} ifelse not {exit} if
    a j a j 1 sub get put keys j keys j 1 sub get put /j j 1 sub def} loop
  a j item put keys j k put} for a end} def
/pEnum {5 dict begin /a exch def [0 1 a length 1 sub {/i exch def [i a i get]} for] end} bind def
/pZip {6 dict begin /b exch def /a exch def [0 1 a length b length pMin 1 sub {/i exch def [a i get b i get]} for] end} bind def
/pRight {exch 1 3 -1 roll bitshift pDiv} bind def
"""
class Comp:
 def __init__(self,s):
  self.tree=ast.parse(s);self.funs={n.name for n in self.tree.body if isinstance(n,ast.FunctionDef)};self.serial=0;self.loops=[]
 def tmp(self,p='t'):
  self.serial+=1;return f'priv{p}{self.serial}'
 def bad(self,n):
  raise ValueError('Unsupported workstation syntax: '+ast.unparse(n)[:250])
 def name(self,x):return 'w_'+x
 def store(self,t):
  if isinstance(t,ast.Name):return '/'+self.name(t.id)+' exch def'
  if isinstance(t,(ast.Tuple,ast.List)):return 'aload pop '+' '.join(self.store(e) for e in reversed(t.elts))
  if isinstance(t,ast.Subscript) and not isinstance(t.slice,ast.Slice):
   v=self.tmp();return f'/{v} exch def '+self.e(t.value)+' '+self.e(t.slice)+f' {v} pPut'
  self.bad(t)
 def bin(self,op):
  return {ast.Add:'pAdd',ast.Sub:'sub',ast.Mult:'pMul',ast.FloorDiv:'pDiv',ast.Mod:'pMod',ast.BitAnd:'and',ast.BitOr:'or',ast.BitXor:'xor',ast.LShift:'bitshift',ast.RShift:'pRight',ast.Pow:'exp cvi'}[type(op)]
 def comp(self,a,op,b):
  o={ast.Eq:'pSeqEq',ast.NotEq:'pSeqEq not',ast.Lt:'lt',ast.Gt:'gt',ast.LtE:'le',ast.GtE:'ge',ast.In:'pContains',ast.NotIn:'pContains not',ast.Is:'eq',ast.IsNot:'ne'}[type(op)]
  return self.e(a)+' '+self.e(b)+' '+o
 def e(self,n):
  if isinstance(n,ast.Constant):
   x=n.value
   if x is None:return 'null'
   if type(x)==bool:return str(x).lower()
   if type(x)==int:return str(x)
   self.bad(n)
  if isinstance(n,ast.Name):return self.name(n.id)
  if isinstance(n,(ast.List,ast.Tuple)):return '['+' '.join(self.e(x) for x in n.elts)+']'
  if isinstance(n,ast.BinOp):return self.e(n.left)+' '+self.e(n.right)+' '+self.bin(n.op)
  if isinstance(n,ast.UnaryOp):
   return self.e(n.operand)+' '+{ast.USub:'neg',ast.UAdd:'',ast.Not:'pTruth not',ast.Invert:'not'}[type(n.op)]
  if isinstance(n,ast.BoolOp):
   return self.e(n.values[0])+''.join(' dup pTruth '+('not ' if isinstance(n.op,ast.Or) else '')+'{pop '+self.e(x)+'} if' for x in n.values[1:])
  if isinstance(n,ast.Compare):
   vals=[n.left,*n.comparators];pieces=[self.comp(vals[i],op,vals[i+1]) for i,op in enumerate(n.ops)]
   return pieces[0]+''.join(' dup {pop '+z+'} if' for z in pieces[1:])
  if isinstance(n,ast.IfExp):return self.e(n.test)+' pTruth {'+self.e(n.body)+'} {'+self.e(n.orelse)+'} ifelse'
  if isinstance(n,ast.Subscript):
   k=n.slice
   if isinstance(k,ast.Slice):
    if k.step and isinstance(k.step,ast.UnaryOp) and ast.literal_eval(k.step)==-1 and not k.lower and not k.upper:return self.e(n.value)+' pRev'
    if k.step and ast.literal_eval(k.step)!=1:self.bad(n)
    return self.e(n.value)+' '+(self.e(k.lower) if k.lower else 'null')+' '+(self.e(k.upper) if k.upper else 'null')+' pSlice'
   return self.e(n.value)+' '+self.e(k)+' pGet'
  if isinstance(n,(ast.ListComp,ast.GeneratorExp)):
   body=self.e(n.elt)
   for gen in reversed(n.generators):
    for test in reversed(gen.ifs):body=self.e(test)+' pTruth {'+body+'} if'
    body=self.e(gen.iter)+' {'+self.store(gen.target)+' '+body+'} forall'
   return '12 dict begin [ '+body+' ] end'
  if isinstance(n,ast.Call):
   if isinstance(n.func,ast.Attribute) and n.func.attr=='copy':return self.e(n.func.value)+' dup length array copy'
   if isinstance(n.func,ast.Name) and n.func.id in ('sorted','min','max') and n.keywords:
    f=n.func.id;k=next((v.value for v in n.keywords if v.arg=='key'),None)
    rev=next((bool(ast.literal_eval(v.value)) for v in n.keywords if v.arg=='reverse'),False)
    if k is None: keyproc='{}'
    elif isinstance(k,ast.Lambda):keyproc='{16 dict begin /'+self.name(k.args.args[0].arg)+' exch def '+self.e(k.body)+' end}'
    else:self.bad(n)
    return self.e(n.args[0])+' '+keyproc+' '+('true' if rev or f=='max' else 'false')+' pKeySort'+(' 0 get' if f!='sorted' else '')
   if not isinstance(n.func,ast.Name) or n.keywords:self.bad(n)
   f=n.func.id;args=[self.e(x) for x in n.args];v=' '.join(args)
   if f in self.funs:return v+' fn_'+f
   if f=='range':return ' '.join((['0',args[0],'1'] if len(args)==1 else args+['1'] if len(args)==2 else args))+' pRange'
   if f in ('min','max'):
    op='pMin' if f=='min' else 'pMax'
    return args[0]+(' dup 0 get exch {'+op+'} forall' if len(args)==1 else ''.join(' '+a+' '+op for a in args[1:]))
   if f=='int':return v+' dup type /booleantype eq {{1}{0} ifelse}{cvi} ifelse'
   if f in ('list','tuple'):return (v+' dup length array copy') if args else '[]'
   if f=='all':return v+' true exch {pTruth and} forall'
   if f=='any':return v+' false exch {pTruth or} forall'
   if f in ('len','sum','sorted','reversed','abs','bool','enumerate','zip'):return v+' '+{'len':'length','sum':'pSum','sorted':'pSort','reversed':'pRev','abs':'abs','bool':'pTruth','enumerate':'pEnum','zip':'pZip'}[f]
  self.bad(n)
 def ctrl(self,ss):
  return any(isinstance(a,(ast.Return,ast.Continue,ast.Break)) for st in ss for a in ast.walk(st))
 def block(self,ss):
  out=[]
  for i,n in enumerate(ss):
   out.append(self.s(n))
   if i+1<len(ss) and self.ctrl([n]):
    guard='didReturn not'
    if self.loops:
     b,c=self.loops[-1];guard+=f' {b} not and {c} not and'
    out.append(guard+' {\n'+self.block(ss[i+1:])+'\n} if');break
  return '\n'.join(x for x in out if x)
 def s(self,n):
  if isinstance(n,ast.Return):return (self.e(n.value) if n.value else 'null')+' /returnValue exch def /didReturn true def'
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   ts=n.targets if isinstance(n,ast.Assign) else [n.target]
   return self.e(n.value)+' '+('dup '*(len(ts)-1))+' '.join(self.store(t) for t in ts)
  if isinstance(n,ast.AugAssign):return self.e(n.target)+' '+self.e(n.value)+' '+self.bin(n.op)+' '+self.store(n.target)
  if isinstance(n,ast.Expr):
   v=n.value
   if isinstance(v,ast.Constant) and isinstance(v.value,str):return ''
   if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr in ('append','extend'):
    t=v.func.value
    if not isinstance(t,(ast.Name,ast.Subscript)):self.bad(n)
    x=self.e(v.args[0]);return self.e(t)+' '+('['+x+']' if v.func.attr=='append' else x)+' pCat '+self.store(t)
   return self.e(v)+' pop'
  if isinstance(n,ast.If):
   a=self.e(n.test)+' pTruth {\n'+self.block(n.body)+'\n}';return a+(' {\n'+self.block(n.orelse)+'\n} ifelse' if n.orelse else ' if')
  if isinstance(n,(ast.For,ast.While)):
   if n.orelse:self.bad(n)
   b,c=self.tmp('break'),self.tmp('skip');self.loops.append((b,c))
   basic=f'didReturn {b} or {{exit}} if /{c} false def\n'
   if isinstance(n,ast.For):
    code=self.e(n.iter)+' {\n'+self.store(n.target)+'\n'+basic+self.block(n.body)+'\n} forall'
   else:code='{\n'+basic+self.e(n.test)+' pTruth not {exit} if\n'+self.block(n.body)+'\n} loop'
   self.loops.pop();return f'/{b} false def /{c} false def\n'+code
  if isinstance(n,ast.Continue):return '/'+self.loops[-1][1]+' true def'
  if isinstance(n,ast.Break):return '/'+self.loops[-1][0]+' true def'
  if isinstance(n,ast.Pass):return ''
  self.bad(n)
 def program(self):
  out=['%!PS-Adobe-3.0','% Numeric helpers used by the device filter.',LIB]
  for n in self.tree.body:
   if isinstance(n,ast.FunctionDef):
    if n.args.defaults or n.args.kwarg or n.args.vararg:self.bad(n)
    code=self.block(n.body)
    out+=['% '+n.name, '/fn_'+n.name+' {', '100 dict begin',*['/'+self.name(a.arg)+' exch def' for a in reversed(n.args.args)],'/didReturn false def /returnValue null def',code,'returnValue end','} def']
   elif isinstance(n,(ast.Import,ast.ImportFrom)):
    if isinstance(n,ast.ImportFrom) and n.module in ('__future__','typing'):continue
    self.bad(n)
   else:out.append(self.s(n))
  assert 'compute' in self.funs
  return '\n'.join(out)+'\n/pressfilter { fn_compute } def\n'
def translate(s):
 from desugar import normalized
 return Comp(normalized(s)).program()
