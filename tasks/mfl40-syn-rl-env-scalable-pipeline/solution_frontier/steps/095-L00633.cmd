cat > /tmp/lab/jqcompile.py <<'PY'
"""Compile imperative JSON-transform semantics into a self-contained jq 1.6 filter.
Structured statements thread a record of function-local bindings through native jq filters."""
import ast,json
from pscompile import Comp
def q(v):return json.dumps(v,ensure_ascii=True,separators=(',',':'))
LIB=r'''
def w_truth: if .==null or .==false or .==0 or .=="" or .==[] or .=={} then false else true end;
def w_seq: if type=="object" then keys_unsorted elif type=="string" then explode|map([.]|implode) else . end;
def w_slice($a;$b;$c): .[$a:$b] | if $c == -1 then reverse else . end;
def w_contains($a;$b): if ($b|type)=="object" then ($b|has($a)) elif ($b|type)=="string" then ($b|contains($a)) else any($b[]; .==$a) end;
def w_mul($a;$b): if ($a|type)=="array" then [range(0;$b) as $i | $a[]] elif ($b|type)=="array" then [range(0;$a) as $i | $b[]] else $a*$b end;
def w_int: if type=="boolean" then (if . then 1 else 0 end) elif type=="string" then tonumber else (if .<0 then ceil else floor end) end;
'''
class JQ(Comp):
 def __init__(self,src):
  super().__init__(src);self.globals={};self.defined=set()
  for n in self.tree.body:
   if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
    try:self.globals[n.targets[0].id]=ast.literal_eval(n.value)
    except:pass
 def var(self,x):return '.['+q('v_'+x)+']'
 def path(self,t):
  if isinstance(t,ast.Name):return [q('v_'+t.id)]
  if isinstance(t,ast.Subscript) and not isinstance(t.slice,ast.Slice):return self.path(t.value)+[self.e(t.slice)]
  self.bad(t)
 def set(self,t,v):
  temp='$'+self.tmp('val')
  if isinstance(t,(ast.Tuple,ast.List)):
   return '(('+v+') as '+temp+' | '+' | '.join(self.set(x,temp+'['+str(i)+']') for i,x in enumerate(t.elts))+')'
  return 'setpath(['+','.join(self.path(t))+']; ('+v+'))'
 def marked(self,n):return q(n)
 def op(self,l,o,r):
  if isinstance(o,ast.FloorDiv):return '(('+l+') / ('+r+') | floor)'
  if isinstance(o,ast.Mod):return '(('+l+') - (('+l+') / ('+r+') | floor) * ('+r+'))'
  if isinstance(o,ast.Mult):return 'w_mul(('+l+');('+r+'))'
  if isinstance(o,ast.Pow):return 'pow(('+l+');('+r+'))'
  op={ast.Add:'+',ast.Sub:'-',ast.Div:'/'}[type(o)];return '(('+l+') '+op+' ('+r+'))'
 def compare(self,a,o,b):
  l,r=self.e(a),self.e(b)
  if isinstance(o,(ast.In,ast.NotIn)):return '(w_contains(('+l+');('+r+'))'+(' | not' if isinstance(o,ast.NotIn) else '')+')'
  op={ast.Eq:'==',ast.NotEq:'!=',ast.Lt:'<',ast.LtE:'<=',ast.Gt:'>',ast.GtE:'>=',ast.Is:'==',ast.IsNot:'!='}[type(o)]
  return '(('+l+') '+op+' ('+r+'))'
 def e(self,n):
  if isinstance(n,ast.Constant):
   if isinstance(n.value,(str,int,bool,float)) or n.value is None:return q(n.value)
   self.bad(n)
  if isinstance(n,ast.Name):
   return q(self.globals[n.id]) if n.id in self.globals else self.var(n.id)
  if isinstance(n,(ast.Tuple,ast.List)):return '['+','.join('('+self.e(e)+')' for e in n.elts)+']'
  if isinstance(n,ast.Dict):
   v='{}'
   for k,x in zip(n.keys,n.values):
    if k is None:v+=' + ('+self.e(x)+')'
    else:v+=' + { (('+self.e(k)+')|tostring): ('+self.e(x)+') }'
   return '('+v+')'
  if isinstance(n,ast.BinOp):return self.op(self.e(n.left),n.op,self.e(n.right))
  if isinstance(n,ast.UnaryOp):
   a=self.e(n.operand)
   if isinstance(n.op,ast.Not):return '(('+a+')|w_truth|not)'
   if isinstance(n.op,ast.USub):return '(-('+a+'))'
   if isinstance(n.op,ast.UAdd):return a
   self.bad(n)
  if isinstance(n,ast.BoolOp):
   r=self.e(n.values[-1])
   for x in reversed(n.values[:-1]):
    l=self.e(x);v='$'+self.tmp('bool')
    r='(('+l+') as '+v+' | if ('+v+'|w_truth) then '+(r if isinstance(n.op,ast.And) else v)+' else '+(v if isinstance(n.op,ast.And) else r)+' end)'
   return r
  if isinstance(n,ast.Compare):
   vv=[n.left,*n.comparators];return '('+' and '.join(self.compare(vv[i],o,vv[i+1]) for i,o in enumerate(n.ops))+')'
  if isinstance(n,ast.IfExp):return '(if ('+self.e(n.test)+'|w_truth) then '+self.e(n.body)+' else '+self.e(n.orelse)+' end)'
  if isinstance(n,ast.Subscript):
   v=self.e(n.value);s=n.slice
   if isinstance(s,ast.Slice):
    if s.step:
     val=ast.literal_eval(s.step)
     if val==-1 and s.lower is None and s.upper is None:return '(('+v+')|reverse)'
     if val!=1:self.bad(n)
    return '('+v+')['+(self.e(s.lower) if s.lower else '')+':'+(self.e(s.upper) if s.upper else '')+']'
   return '('+v+')['+self.e(s)+']'
  if isinstance(n,(ast.ListComp,ast.GeneratorExp,ast.SetComp,ast.DictComp)):
   p=''
   for gen in n.generators:
    it='$'+self.tmp('item');p+='('+self.e(gen.iter)+'|w_seq)[] as '+it+' | '+self.set(gen.target,it)+' | '
    for cond in gen.ifs:p+='select(('+self.e(cond)+')|w_truth) | '
   if isinstance(n,ast.DictComp):return '(['+p+' {key:(('+self.e(n.key)+')|tostring),value:('+self.e(n.value)+')}] | from_entries)'
   return '(['+p+self.e(n.elt)+']'+(' | unique' if isinstance(n,ast.SetComp) else '')+')'
  if isinstance(n,ast.JoinedStr):
   pieces=[]
   for v in n.values:
    if isinstance(v,ast.Constant):pieces.append(q(v.value))
    elif isinstance(v,ast.FormattedValue) and v.format_spec is None:pieces.append('('+self.e(v.value)+'|tostring)')
    else:self.bad(n)
   return '('+' + '.join(pieces)+')'
  if isinstance(n,ast.Call):
   if isinstance(n.func,ast.Name) and n.func.id in ('sorted','max','min') and any(k.arg=='key' for k in n.keywords):
    f=n.func.id;x=self.e(n.args[0]);key=next(k.value for k in n.keywords if k.arg=='key')
    if not isinstance(key,ast.Lambda):self.bad(n)
    state='$'+self.tmp('env');a=key.args.args[0].arg;cmp=self.e(key.body)
    rev=any(k.arg=='reverse' and ast.literal_eval(k.value) for k in n.keywords)
    return '(. as '+state+' | ('+x+') | sort_by(. as $it | '+state+' | '+self.set(ast.Name(id=a), '$it')+' | '+cmp+')'+(' | reverse' if rev else '')+(' | .[0]' if f=='min' else ' | .[-1]' if f=='max' else '')+')'
   args=[self.e(v) for v in n.args]
   if isinstance(n.func,ast.Attribute):
    a=self.e(n.func.value);f=n.func.attr
    if f=='get':
     k=args[0];d=args[1] if len(args)>1 else 'null'
     return '(if ('+a+' | type)=="object" and ('+k+' as $ky | '+a+' | has($ky)) then ('+a+')['+k+'] else '+d+' end)'
    if f in ('keys','values','items','copy'):return '('+a+{'keys':' | keys_unsorted','values':' | [.[]]','items':' | [to_entries[] | [.key,.value]]','copy':''}[f]+')'
    if f in ('startswith','endswith','split','join','lower','upper','strip','index','count'):
     if f=='join':return '(('+a+') as $sep | '+args[0]+' | join($sep))'
     if f in ('lower','upper','strip'):return '('+a+' | '+{'lower':'ascii_downcase','upper':'ascii_upcase','strip':'gsub("^\\\\s+|\\\\s+$";"")'}[f]+')'
     if f=='count':return '(('+args[0]+') as $el | ['+a+'[]|select(.==$el)]|length)'
     return '(('+args[0]+') as $arg | '+a+' | '+f+'($arg))'
    self.bad(n)
   if not isinstance(n.func,ast.Name):self.bad(n)
   f=n.func.id
   if f in self.funs:return 'fn_'+f+('('+';'.join('('+x+')' for x in args)+')' if args else '')
   if f=='range':return '[range('+';'.join('('+x+')' for x in args)+')]'
   if f in ('len','int','float','str','bool','abs','sum','all','any','reversed','list','tuple','set','max','min','sorted'):
    if not args and f in ('list','set','tuple'):return '[]'
    v=args[0] if len(args)==1 else '['+','.join('('+x+')' for x in args)+']'
    z={'len':'length','int':'w_int','float':'tonumber','str':'tostring','bool':'w_truth','abs':'fabs','sum':'(add // 0)','all':'all(.[];w_truth)','any':'any(.[];w_truth)','reversed':'reverse','list':'w_seq','tuple':'w_seq','set':'unique','max':'max','min':'min','sorted':'sort'}[f]
    if f=='sorted' and any(k.arg=='reverse' and ast.literal_eval(k.value) for k in n.keywords):z+=' | reverse'
    return '(('+v+')|'+z+')'
   if f=='enumerate':return '(('+args[0]+') | to_entries | map([.key'+(' + '+args[1] if len(args)>1 else '')+',.value]))'
   if f=='zip':
    return '(['+','.join('('+a+')' for a in args)+'] as $as | [range(0;($as|map(length)|min)) as $i | $as|map(.[$i])])'
   if f=='dict' and not args:return '{}'
   self.bad(n)
  self.bad(n)
 def block(self,ss):
  out=[]
  for i,n in enumerate(ss):
   out.append(self.s(n))
   if i+1<len(ss) and self.ctrl([n]):
    guard='(._returned|not)'
    if self.loops:
     b,c=self.loops[-1];guard+=f' and (.{b}|not) and (.{c}|not)'
    out.append('if '+guard+' then '+self.block(ss[i+1:])+' else . end');break
  return '(\n'+' |\n'.join(x for x in out if x)+'\n)' if any(out) else '.'
 def s(self,n):
  if isinstance(n,ast.Return):return '._result = ('+(self.e(n.value) if n.value else 'null')+') | ._returned = true'
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   if n.value is None:return '.'
   ts=n.targets if isinstance(n,ast.Assign) else [n.target];v=self.e(n.value)
   if len(ts)==1:return self.set(ts[0],v)
   t='$'+self.tmp('alias');return '('+v+') as '+t+' | '+' | '.join(self.set(x,t) for x in ts)
  if isinstance(n,ast.AugAssign):return self.set(n.target,self.op(self.e(n.target),n.op,self.e(n.value)))
  if isinstance(n,ast.Expr):
   e=n.value
   if isinstance(e,ast.Constant):return '.'
   if isinstance(e,ast.Call) and isinstance(e.func,ast.Attribute):
    t=e.func.value;f=e.func.attr
    if f in ('append','extend','update'):
     a=self.e(e.args[0]);return self.set(t,'('+self.e(t)+' + '+('['+a+']' if f=='append' else '('+a+')')+')')
    if f=='sort':
     sn=ast.Call(func=ast.Name(id='sorted'),args=[t],keywords=e.keywords);return self.set(t,self.e(sn))
    if f=='reverse':return self.set(t,'('+self.e(t)+'|reverse)')
   return '('+self.e(e)+') as $ignored | .'
  if isinstance(n,ast.If):return 'if ('+self.e(n.test)+'|w_truth) then '+self.block(n.body)+' else '+self.block(n.orelse)+' end'
  if isinstance(n,(ast.While,ast.For)):
   if n.orelse:self.bad(n)
   b,c=self.tmp('break'),self.tmp('skip');self.loops.append((b,c))
   if isinstance(n,ast.While):
    code='until(._returned or .'+b+' or (('+self.e(n.test)+')|w_truth|not); .'+c+' = false | '+self.block(n.body)+')'
   else:
    seq='$'+self.tmp('seq');it='$'+self.tmp('item')
    code='(('+self.e(n.iter)+')|w_seq) as '+seq+' | reduce '+seq+'[] as '+it+' (. ; if ._returned or .'+b+' then . else .'+c+' = false | '+self.set(n.target,it)+' | '+self.block(n.body)+' end)'
   self.loops.pop();return '.'+b+' = false | .'+c+' = false | '+code
  if isinstance(n,ast.Continue):return '.'+self.loops[-1][1]+' = true'
  if isinstance(n,ast.Break):return '.'+self.loops[-1][0]+' = true'
  if isinstance(n,ast.Pass):return '.'
  if isinstance(n,ast.Delete):
   return ' | '.join('delpaths([['+','.join(self.path(x))+']])' for x in n.targets)
  self.bad(n)
 def program(self):
  defs={n.name:n for n in self.tree.body if isinstance(n,ast.FunctionDef)}
  for n in self.tree.body:
   if isinstance(n,(ast.Expr,ast.FunctionDef,ast.Assign,ast.AnnAssign)):continue
   if isinstance(n,ast.ImportFrom) and n.module in ('typing','__future__'):continue
   self.bad(n)
  out=['# Deployment filter. Each calculation has its own local binding record.',LIB]
  def add(name,active):
   if name in self.defined:return
   n=defs[name]
   for x in ast.walk(n):
    if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id in defs and x.func.id!=name:
     if x.func.id in active:raise ValueError('mutual recursion')
     add(x.func.id,active|{name})
   if n.args.defaults or n.args.kwarg or n.args.vararg:self.bad(n)
   par=[a.arg for a in n.args.args];bind='{'+','.join(q('v_'+a)+':$arg_'+a for a in par)+'}'
   out.append('def fn_'+name+('('+';'.join('$arg_'+a for a in par)+')' if par else '')+':\n'+bind+' | '+self.block(n.body)+' | ._result;')
   self.defined.add(name)
  add('compute',set());return '\n\n'.join(out)+'\n\nfn_compute(.)\n'
def translate(src):return JQ(src).program()
PY
cd /tmp/lab && python3 - <<'PY'
import jqcompile
from pathlib import Path
s='''def f(x,y):
    return (x%y) + (x//y)
def compute(d):
    rows=[]
    for k,vs in d.items():
        cnt=0
        for i,v in enumerate(vs):
            if v < 0:
                continue
            cnt += f(v+len(k),3)
        rows.append([k,cnt])
    return sorted(rows,key=lambda row: [-row[1],row[0]])
'''
p=Path('/tmp/lab/tmp/check.jq');p.write_text(jqcompile.translate(s));ns={};exec(s,ns);print(ns['compute']({'foo':[3,2],'bar':[0,-1,8]}))
PY
docker run --rm -i --network none -v /tmp/lab/tmp/check.jq:/f:ro lab-jq jq -c -f /f <<'EOF'
{"foo":[3,2],"bar":[0,-1,8]}
EOF