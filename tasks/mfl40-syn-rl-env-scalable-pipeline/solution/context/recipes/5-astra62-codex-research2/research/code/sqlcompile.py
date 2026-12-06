"""Lower a bounded procedural report to a standalone read-only SQLite recursive query.
The query uses JSON locals, ordinary conditional control flow and a call stack; each row is a separate job."""
import ast,copy,json,re
def L(s):return "'"+str(s).replace("'","''")+"'"
def C(x):return L(json.dumps(x,separators=(',',':'),ensure_ascii=True))
def V(e):return "json_extract(("+e+"),'$')"
def J(e):return 'json_quote(('+e+'))'
def Jb(e):return "(CASE WHEN ("+e+") THEN 'true' ELSE 'false' END)"
def jt(e):return 'json_type('+e+')'
def truth(e):
 return "(CASE "+jt(e)+" WHEN 'null' THEN 0 WHEN 'false' THEN 0 WHEN 'integer' THEN "+V(e)+"<>0 WHEN 'real' THEN "+V(e)+"<>0 WHEN 'text' THEN length("+V(e)+")<>0 WHEN 'array' THEN json_array_length("+e+")<>0 WHEN 'object' THEN "+e+"<>'{}' ELSE 1 END)"
def elem(a):return f"(CASE {a}.type WHEN 'object' THEN {a}.value WHEN 'array' THEN {a}.value WHEN 'true' THEN 'true' WHEN 'false' THEN 'false' ELSE json_quote({a}.value) END)"
def apath(k):return "CASE WHEN "+jt(k)+"='integer' THEN CASE WHEN "+V(k)+"<0 THEN '[#'||"+V(k)+"||']' ELSE '['||"+V(k)+"||']' END ELSE '.'||json_quote("+V(k)+") END"
def cat(a,b):
 return "(SELECT json_group_array(json(j)) FROM (SELECT "+elem('ea')+" AS j FROM json_each("+a+") ea UNION ALL SELECT "+elem('eb')+" FROM json_each("+b+") eb))"
def seq(e):return "(CASE "+jt(e)+" WHEN 'object' THEN (SELECT json_group_array(key) FROM json_each("+e+")) ELSE "+e+" END)"
class SQL:
 def __init__(self,s):
  self.tree=ast.parse(s);self.funcs={x.name:x for x in self.tree.body if isinstance(x,ast.FunctionDef)};self.labels={};self.ir=[];self.serial=0;self.loops=[];self.g={};self.alias={};self.function=''
  for n in self.tree.body:
   if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
    try:self.g[n.targets[0].id]=ast.literal_eval(n.value)
    except:pass
 def bad(self,x):raise ValueError('SQL lowering unsupported: '+ast.unparse(x)[:150])
 def tmp(self):self.serial+=1;return 't'+str(self.serial)
 def ref(self,n):return "(COALESCE(loc->"+L('$."'+n+'"')+",'null'))"
 def label(self):return '@L'+self.tmp()+'@'
 def mark(self,l):self.labels[l]=len(self.ir)
 def emit(self,loc=None,pc=None,stack=None,note=''):
  self.ir.append((loc,pc,stack,note or self.function))
 def save(self,n,e):
  self.emit("json_set(loc,"+L('$."'+n+'"')+",json("+e+"))");return self.ref(n)
 def put(self,e):return self.save(self.tmp(),e)
 def jump(self,l):self.emit(pc=l)
 def branch(self,condition,yes,no):self.emit(pc='CASE WHEN '+condition+' THEN '+yes+' ELSE '+no+' END')
 def name(self,n):return self.alias.get(n,'v_'+n)
 def path(self,t):
  if isinstance(t,ast.Name):return L('$."'+self.name(t.id)+'"')
  if isinstance(t,ast.Subscript) and not isinstance(t.slice,ast.Slice):return self.path(t.value)+'||('+apath(self.e(t.slice))+')'
  self.bad(t)
 def store(self,t,val):
  if isinstance(t,(ast.Tuple,ast.List)):
   a=self.put(val)
   for i,it in enumerate(t.elts):self.store(it,"("+a+"->"+L('$['+str(i)+']')+")")
  else:self.emit("json_set(loc,"+self.path(t)+",json("+val+"))")
 def op(self,a,o,b):
  x,y=V(a),V(b)
  if isinstance(o,ast.Add):
   return "(CASE "+jt(a)+" WHEN 'array' THEN "+cat(a,b)+" WHEN 'text' THEN "+J(x+'||'+y)+" ELSE "+J(x+'+'+y)+" END)"
  if isinstance(o,ast.Mult):
   # list repetition, including nested empty array initialization
   def rep(lst,cnt):return "(WITH RECURSIVE r(i) AS (SELECT 0 WHERE "+cnt+">0 UNION ALL SELECT i+1 FROM r WHERE i+1<"+cnt+") SELECT json_group_array(json("+elem('e')+")) FROM r,json_each("+lst+") e)"
   return "(CASE WHEN "+jt(a)+"='array' THEN "+rep(a,y)+" WHEN "+jt(b)+"='array' THEN "+rep(b,x)+" ELSE "+J(x+'*'+y)+" END)"
  if isinstance(o,(ast.FloorDiv,ast.Mod)):
   div='(('+x+'/'+y+')-(('+x+'%'+y+')<>0 AND (('+x+'<0)<>('+y+'<0))))'
   return J(div if isinstance(o,ast.FloorDiv) else x+' - '+y+'*'+div)
  if isinstance(o,ast.BitXor):return J('(('+x+'|'+y+')-('+x+'&'+y+'))')
  op={ast.Sub:'-',ast.BitAnd:'&',ast.BitOr:'|',ast.LShift:'<<',ast.RShift:'>>'}[type(o)]
  return J('('+x+')'+op+'('+y+')')
 def comparison(self,a,o,b):
  if isinstance(o,(ast.In,ast.NotIn)):
   v="(CASE "+jt(b)+" WHEN 'object' THEN EXISTS(SELECT 1 FROM json_each("+b+") e WHERE e.key="+V(a)+") WHEN 'text' THEN instr("+V(b)+","+V(a)+")>0 ELSE EXISTS(SELECT 1 FROM json_each("+b+") e WHERE "+elem('e')+'='+a+") END)"
   return 'NOT ('+v+')' if isinstance(o,ast.NotIn) else v
  if isinstance(o,(ast.Eq,ast.NotEq,ast.Is,ast.IsNot)):
   eq="(CASE WHEN "+jt(a)+" IN ('array','object') AND "+jt(a)+'='+jt(b)+" THEN NOT EXISTS(SELECT fullkey,type,atom FROM json_tree("+a+") EXCEPT SELECT fullkey,type,atom FROM json_tree("+b+")) AND NOT EXISTS(SELECT fullkey,type,atom FROM json_tree("+b+") EXCEPT SELECT fullkey,type,atom FROM json_tree("+a+")) ELSE "+V(a)+' IS '+V(b)+" END)"
   return 'NOT '+eq if isinstance(o,(ast.NotEq,ast.IsNot)) else eq
  op={ast.Lt:'<',ast.LtE:'<=',ast.Gt:'>',ast.GtE:'>='}[type(o)];return '('+V(a)+op+V(b)+')'
 def e(self,n):
  if isinstance(n,ast.Constant):return C(n.value)
  if isinstance(n,ast.Name):return C(self.g[n.id]) if n.id in self.g else self.ref(self.name(n.id))
  if isinstance(n,(ast.List,ast.Tuple)):
   return self.put('json_array('+','.join('json('+self.e(x)+')' for x in n.elts)+')')
  if isinstance(n,ast.Dict):
   a=[]
   for k,v in zip(n.keys,n.values):
    if k is None:self.bad(n)
    a+=['CAST('+V(self.e(k))+' AS TEXT)','json('+self.e(v)+')']
   return self.put('json_object('+','.join(a)+')')
  if isinstance(n,ast.BinOp):
   if isinstance(n.op,ast.Pow):
    a=self.e(n.left)
    if isinstance(n.right,ast.Constant) and type(n.right.value) is int and 0<=n.right.value<=14:
     v="'1'"
     for _ in range(n.right.value):v=self.put(J(V(v)+'*'+V(a)))
     return v
    return self.put(J('pow('+V(a)+','+V(self.e(n.right))+')'))
   if isinstance(n.op,ast.Div):return self.put(J('CAST('+V(self.e(n.left))+' AS REAL)/'+V(self.e(n.right))))
   return self.put(self.op(self.e(n.left),n.op,self.e(n.right)))
  if isinstance(n,ast.UnaryOp):
   a=self.e(n.operand)
   if isinstance(n.op,ast.Not):return self.put(Jb('NOT '+truth(a)))
   if isinstance(n.op,ast.UAdd):return a
   return self.put(J(('~' if isinstance(n.op,ast.Invert) else '-')+V(a)))
  if isinstance(n,ast.JoinedStr):
   vals=[]
   for u in n.values:
    if isinstance(u,ast.Constant):vals.append(L(u.value))
    elif isinstance(u,ast.FormattedValue) and u.format_spec is None:vals.append("CAST("+V(self.e(u.value))+" AS TEXT)")
    else:self.bad(n)
   return self.put(J("||".join(vals) if vals else "''"))
  if isinstance(n,ast.Subscript):
   a=self.e(n.value);s=n.slice
   if isinstance(s,ast.Slice):
    if s.step and ast.literal_eval(s.step)!=1:self.bad(n)
    lo=V(self.e(s.lower)) if s.lower else '0';hi=V(self.e(s.upper)) if s.upper else '1000000000';N='json_array_length('+a+')'
    def norm(x):return "(CASE WHEN "+x+"<0 THEN "+N+"+"+x+" ELSE "+x+" END)"
    return self.put("(SELECT json_group_array(json("+elem('e')+")) FROM json_each("+a+") e WHERE e.key>="+norm(lo)+" AND e.key<"+norm(hi)+")")
   k=self.e(s);return self.put("COALESCE(("+a+")->('$'||("+apath(k)+")),'null')")
  if isinstance(n,ast.Compare):
   vals=[self.e(n.left),*[self.e(x) for x in n.comparators]]
   return self.put(Jb(' AND '.join('('+self.comparison(vals[i],op,vals[i+1])+')' for i,op in enumerate(n.ops))))
  if isinstance(n,(ast.IfExp,ast.BoolOp)):
   dest=self.tmp();end=self.label()
   if isinstance(n,ast.IfExp):
    a=self.label();b=self.label();self.branch(truth(self.e(n.test)),a,b);self.mark(a);self.save(dest,self.e(n.body));self.jump(end);self.mark(b);self.save(dest,self.e(n.orelse))
   else:
    for i,x in enumerate(n.values):
     self.save(dest,self.e(x))
     if i+1<len(n.values):
      cont=self.label();test=truth(self.ref(dest));self.branch(test,cont if isinstance(n.op,ast.And) else end,end if isinstance(n.op,ast.And) else cont);self.mark(cont)
   self.mark(end);return self.ref(dest)
  if isinstance(n,(ast.ListComp,ast.GeneratorExp,ast.DictComp)):
   dest=self.tmp();self.save(dest,"'{}'" if isinstance(n,ast.DictComp) else "'[]'");before=dict(self.alias)
   def comp(i):
    if i==len(n.generators):
     if isinstance(n,ast.DictComp):
      k=self.e(n.key);v=self.e(n.value);self.save(dest,"json_set("+self.ref(dest)+",'$.'||json_quote(CAST("+V(k)+" AS TEXT)),json("+v+"))")
     else:
      v=self.e(n.elt);self.save(dest,"json_insert("+self.ref(dest)+",'$[#]',json("+v+"))")
     return
    g=n.generators[i];arr=self.put(seq(self.e(g.iter)))
    for k in ast.walk(g.target):
     if isinstance(k,ast.Name):self.alias[k.id]=self.tmp()
    def body():
     end=self.label()
     for cond in g.ifs:
      cont=self.label();self.branch(truth(self.e(cond)),cont,end);self.mark(cont)
     comp(i+1);self.mark(end)
    self.foreach(g.target,arr,body)
   comp(0);self.alias=before;return self.ref(dest)
  if isinstance(n,ast.Call):
   if isinstance(n.func,ast.Name) and n.func.id in self.funcs:
    fn=self.funcs[n.func.id];args=[self.e(a) for a in n.args]
    if len(fn.args.args)!=len(args) or n.keywords:self.bad(n)
    dest=self.tmp()
    obj='json_object('+','.join(L('v_'+k.arg)+',json('+a+')' for k,a in zip(fn.args.args,args))+')'
    self.emit(obj,'@F_'+fn.name+'@',"json_insert(frames,'$[#]',json_array(pc+1,json(loc),"+L(dest)+"))")
    return self.ref(dest)
   if isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='math':
    f=n.func.attr;args=[V(self.e(v)) for v in n.args]
    if f in ('ceil','floor','trunc','isqrt'):return self.put(J('CAST('+('sqrt' if f=='isqrt' else f)+'('+args[0]+') AS INTEGER)'))
    if f in ('sqrt','sin','cos','atan2','log2','exp','fabs','pow','tan'):return self.put(J(('abs' if f=='fabs' else f)+'('+','.join(args)+')'))
    if f=='gcd' and len(args)==2:return self.put(J('(WITH RECURSIVE gs(a,b) AS (VALUES(abs('+args[0]+'),abs('+args[1]+')) UNION ALL SELECT b,a%b FROM gs WHERE b<>0) SELECT a FROM gs WHERE b=0 LIMIT 1)'))
    self.bad(n)
   if isinstance(n.func,ast.Attribute):
    a=self.e(n.func.value);args=[self.e(k) for k in n.args];f=n.func.attr
    if f=='get':
     k=args[0];d=args[1] if len(args)>1 else "'null'";return self.put("COALESCE(("+a+")->('$'||("+apath(k)+")),"+d+")")
    if f=='keys':return self.put("(SELECT json_group_array(key) FROM json_each("+a+"))")
    if f=='items':return self.put("(SELECT json_group_array(json_array(key,json("+elem('e')+"))) FROM json_each("+a+") e)")
    if f=='values':return self.put("(SELECT json_group_array(json("+elem('e')+")) FROM json_each("+a+") e)")
    if f=='copy':return a
    if f=='join':
     return self.put(J("COALESCE((SELECT group_concat(value,"+V(a)+") FROM json_each("+args[0]+")), '')"))
    if f in ('lower','upper','strip'):return self.put(J({'lower':'lower','upper':'upper','strip':'trim'}[f]+'('+V(a)+')'))
    if f=='startswith':return self.put(Jb('substr('+V(a)+',1,length('+V(args[0])+'))='+V(args[0])))
    self.bad(n)
   if not isinstance(n.func,ast.Name):self.bad(n)
   f=n.func.id;args=[self.e(k) for k in n.args]
   if n.keywords and f!='sorted':self.bad(n)
   if not args and f in ('dict','list','tuple'):return "'{}'" if f=='dict' else "'[]'"
   a=args[0]
   if f=='float':
    if len(n.args)==1 and isinstance(n.args[0],ast.Constant) and str(n.args[0].value) in ('inf','-inf'):return C(1e300 if n.args[0].value=='inf' else -1e300)
    return self.put(J('CAST('+V(a)+' AS REAL)'))
   if f=='round' and len(args)==1:return self.put(J('CAST(round('+V(a)+') AS INTEGER)')) if False else self.put(J('CAST(round('+V(a)+')-CASE WHEN abs('+V(a)+'-CAST('+V(a)+' AS INTEGER))=0.5 AND abs(CAST('+V(a)+' AS INTEGER))%2=0 THEN (CASE WHEN '+V(a)+'<0 THEN -1 ELSE 1 END) ELSE 0 END AS INTEGER)'))
   if f=='len':return self.put(J("(CASE "+jt(a)+" WHEN 'array' THEN json_array_length("+a+") WHEN 'object' THEN (SELECT count(*) FROM json_each("+a+")) ELSE length("+V(a)+") END)"))
   if f=='abs':return self.put(J('abs('+V(a)+')'))
   if f=='int':return self.put(J('CAST('+V(a)+' AS INTEGER)'))
   if f=='str':return self.put(J('CAST('+V(a)+' AS TEXT)'))
   if f=='bool':return self.put(Jb(truth(a)))
   if f in ('list','tuple'):return self.put(seq(a))
   if f in ('min','max','sum'):
    if len(args)>1 and f in ('min','max'):return self.put(J(f+'('+','.join(V(x) for x in args)+')'))
    return self.put(J("(SELECT "+('COALESCE(sum(value),0)' if f=='sum' else f+'(value)')+' FROM json_each('+a+'))'))
   if f in ('all','any'):
    pred='NOT '+truth(elem('e')) if f=='all' else truth(elem('e'))
    return self.put(Jb(('NOT ' if f=='all' else '')+'EXISTS(SELECT 1 FROM json_each('+a+') e WHERE '+pred+')'))
   if f in ('sorted','reversed'):
    order='e.value' if f=='sorted' else 'e.key DESC';rev=False
    for kw in n.keywords:
     if kw.arg=='reverse':rev=bool(ast.literal_eval(kw.value))
     elif kw.arg=='key':
      lam=kw.value
      if not isinstance(lam,ast.Lambda):self.bad(n)
      focus=lam.args.args[0].arg
      def key(z):
       if isinstance(z,ast.Name) and z.id==focus:return elem('e')
       if isinstance(z,ast.Subscript) and isinstance(z.slice,ast.Constant):
        k=z.slice.value;p='$['+str(k)+']' if type(k)==int else '$."'+str(k)+'"';return '('+key(z.value)+'->'+L(p)+')'
       if isinstance(z,ast.UnaryOp) and isinstance(z.op,ast.USub):return J('-'+V(key(z.operand)))
       self.bad(z)
      cols=lam.body.elts if isinstance(lam.body,(ast.List,ast.Tuple)) else [lam.body]
      order=','.join(V(key(x)) for x in cols)
     else:self.bad(n)
    if rev:order=order.replace(',', ' DESC,')+' DESC' if ',' not in order else order+' DESC'
    return self.put("(SELECT json_group_array(json(j)) FROM (SELECT "+elem('e')+" AS j FROM json_each("+a+") e ORDER BY "+order+"))")
   if f=='enumerate':return self.put("(SELECT json_group_array(json_array(key+"+(V(args[1]) if len(args)>1 else '0')+",json("+elem('e')+"))) FROM json_each("+a+") e)")
   if f=='range':
    x,y,d=['0',V(a),'1'] if len(args)==1 else [V(args[0]),V(args[1]),V(args[2]) if len(args)>2 else '1']
    pred='(('+d+'>0 AND i<'+y+') OR ('+d+'<0 AND i>'+y+'))'
    return self.put("(WITH RECURSIVE rr(i) AS (VALUES("+x+") UNION ALL SELECT i+"+d+" FROM rr WHERE "+pred+") SELECT json_group_array(i) FROM rr WHERE "+pred+")")
  self.bad(n)
 def foreach(self,t,arr,body):
  idx=self.tmp();self.save(idx,"'0'");top=self.label();work=self.label();step=self.label();end=self.label();self.mark(top)
  self.branch(V(self.ref(idx))+' < json_array_length('+arr+')',work,end);self.mark(work)
  self.store(t,'('+arr+"->('$['||"+V(self.ref(idx))+"||']'))")
  self.loops.append((end,step));body();self.loops.pop();self.mark(step);self.save(idx,J(V(self.ref(idx))+'+1'));self.jump(top);self.mark(end)
 def block(self,ss):
  for n in ss:self.statement(n)
 def statement(self,n):
  if isinstance(n,(ast.Assign,ast.AnnAssign)):
   if n.value is None:return
   v=self.e(n.value)
   for t in (n.targets if isinstance(n,ast.Assign) else [n.target]):self.store(t,v)
  elif isinstance(n,ast.AugAssign):self.store(n.target,self.op(self.e(n.target),n.op,self.e(n.value)))
  elif isinstance(n,ast.Return):
   v=self.e(n.value) if n.value else "'null'"
   self.emit("json_set(frames->'$[#-1][1]', '$.'||(frames->>'$[#-1][2]'), json("+v+"))","frames->>'$[#-1][0]'","json_remove(frames,'$[#-1]')")
  elif isinstance(n,ast.If):
   a,b,e=self.label(),self.label(),self.label();self.branch(truth(self.e(n.test)),a,b);self.mark(a);self.block(n.body);self.jump(e);self.mark(b);self.block(n.orelse);self.mark(e)
  elif isinstance(n,ast.For):
   if n.orelse:self.bad(n)
   arr=self.put(seq(self.e(n.iter)));self.foreach(n.target,arr,lambda:self.block(n.body))
  elif isinstance(n,ast.While):
   if n.orelse:self.bad(n)
   a,b,e=self.label(),self.label(),self.label();self.mark(a);self.branch(truth(self.e(n.test)),b,e);self.mark(b);self.loops.append((e,a));self.block(n.body);self.loops.pop();self.jump(a);self.mark(e)
  elif isinstance(n,(ast.Break,ast.Continue)):self.jump(self.loops[-1][int(isinstance(n,ast.Continue))])
  elif isinstance(n,ast.Expr):
   if isinstance(n.value,ast.Constant):return
   c=n.value
   if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr in ('append','extend'):
    t=c.func.value;a=self.e(t);v=self.e(c.args[0]);self.store(t,"json_insert("+a+",'$[#]',json("+v+"))" if c.func.attr=='append' else cat(a,v));return
   self.e(n.value)
  elif isinstance(n,ast.Pass):return
  else:self.bad(n)
 def program(self):
  for fn in self.funcs.values():
   self.function=fn.name;self.mark('@F_'+fn.name+'@')
   if fn.args.defaults or fn.args.kwarg or fn.args.vararg:self.bad(fn)
   self.alias={};self.block(fn.body);self.statement(ast.Return())
  param=self.funcs['compute'].args.args[0].arg
  def col(ix,default):
   arr=[(i,row[ix],row[3]) for i,row in enumerate(self.ir) if row[ix] is not None]
   if not arr:return default
   return 'CASE pc\n'+'\n'.join(f' WHEN {i} THEN {s}' for i,s,n in arr)+'\n ELSE '+default+' END'
  text="""-- Recursive per-document report. Each instruction updates only its local bindings.
-- A frame is [return address, caller bindings, destination binding].
WITH RECURSIVE evaluation(batch_id, pc, loc, frames) AS (
  SELECT batch_id, @F_compute@, json_object("""+L('v_'+param)+""", json(payload)), '[[-1,{},"result"]]' FROM source_documents
  UNION ALL
  SELECT batch_id, """+col(1,'pc+1')+',\n'+col(0,'loc')+',\n'+col(2,'frames')+'''
  FROM evaluation WHERE pc >= 0
)
SELECT batch_id, loc->'$.result' AS report_json FROM evaluation WHERE pc=-1;
'''
  return re.sub(r'@(?:F_\w+|Lt\d+)@',lambda m:str(self.labels[m[0]]),text)
def translate(s):from desugar import normalized;return SQL(normalized(s)).program()
