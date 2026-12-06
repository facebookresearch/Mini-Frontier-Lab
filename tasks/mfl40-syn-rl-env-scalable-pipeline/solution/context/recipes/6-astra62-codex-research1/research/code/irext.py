"""Front-end expansion for useful language constructs seen in real domain prototypes."""
import ast,copy
import ircompiler as ir
from ircompiler import lit,reg,fail,Unsupported
Base=ir.Compiler;olds=ir.sop;oldj=ir.jop
def N(s):return ast.Name(id=s,ctx=ast.Load())
def attr(n,k):return ast.Attribute(value=n,attr=k,ctx=ast.Load())
def C(fn,*a):return ast.Call(func=N(fn) if isinstance(fn,str) else fn,args=list(a),keywords=[])
def sub(a,k):return ast.Subscript(value=a,slice=k,ctx=ast.Load())
def ass(t,v):return ast.Assign(targets=[N(t) if isinstance(t,str) else t],value=v)
def cmp(a,op,b):return ast.Compare(left=a,ops=[op],comparators=[b])
def method(x,k,*a):return C(attr(x,k),*a)
def action(x,k,*a):return ast.Expr(method(x,k,*a))
def if_(test,body):return ast.If(test=test,body=body,orelse=[])
def cons(v):return ast.Constant(v)
class Rename(ast.NodeTransformer):
    def __init__(self,ma):self.ma=ma
    def visit_Name(self,n):
        r=copy.copy(n);r.id=self.ma.get(r.id,r.id);return r
class Extended(Base):
    functions={}
    def __init__(self,fn):
        self.serial=0;self.ret=[];self.callpath=[];self.funcs=dict(Extended.functions)
        for n in ast.walk(fn):
            if isinstance(n,ast.FunctionDef) and n is not fn:self.funcs[n.name]=n
        super().__init__(fn)
    def fresh(self):
        self.serial+=1;return '__inner'+str(self.serial)
    def keep(self,x):
        r=self.temp();self.emit('mov',r[1],x);self.rel(x);return r
    def namecopy(self,n):
        k=self.fresh();self.st(ass(k,n));return N(k)
    def expr(self,n):
        if isinstance(n,ast.Slice):fail(n)
        if isinstance(n,ast.Tuple):return self.op('array',*(self.expr(t) for t in n.elts))
        if isinstance(n,ast.Set):return self.op('unique',self.op('array',*(self.expr(t) for t in n.elts)))
        if isinstance(n,ast.Subscript) and isinstance(n.slice,ast.Slice):
            z=n.slice
            if z.step is not None and not (isinstance(z.step,ast.Constant) and z.step.value==1):fail(n)
            return self.op('slice',self.expr(n.value),self.expr(z.lower) if z.lower else lit(None),self.expr(z.upper) if z.upper else lit(None))
        if isinstance(n,(ast.ListComp,ast.SetComp,ast.GeneratorExp,ast.DictComp)):
            gens=copy.deepcopy(n.generators)
            names={t.id for g in gens for t in ast.walk(g.target) if isinstance(t,ast.Name)}
            ren=Rename({s:self.fresh() for s in names})
            dest=self.fresh()
            isdict=isinstance(n,ast.DictComp);self.st(ass(dest,ast.Dict(keys=[],values=[]) if isdict else ast.List(elts=[],ctx=ast.Load())))
            body=[ass(sub(N(dest),ren.visit(copy.deepcopy(n.key))),ren.visit(copy.deepcopy(n.value)))] if isdict else [action(N(dest),'append',ren.visit(copy.deepcopy(n.elt)))]
            for g in reversed(gens):
                for cond in reversed(g.ifs):body=[if_(ren.visit(cond),body)]
                body=[ast.For(target=ren.visit(g.target),iter=ren.visit(g.iter),body=body,orelse=[])]
            self.st(body[0]);v=reg(dest)
            return self.op('unique',v) if isinstance(n,ast.SetComp) else v
        if isinstance(n,ast.Call):
            if isinstance(n.func,ast.Name):
                f=n.func.id
                if f=='isinstance' and len(n.args)==2 and isinstance(n.args[1],ast.Name):return self.op('type_'+n.args[1].id,self.expr(n.args[0]))
                if f in ('list','tuple') and len(n.args)==1:return self.expr(n.args[0])
                if f=='set':return self.op('unique',self.expr(n.args[0])) if n.args else lit([])
                if f=='range':
                    var=self.fresh();t=self.fresh();self.st(ass(var,ast.List(elts=[],ctx=ast.Load())))
                    self.st(ast.For(target=N(t),iter=n,body=[action(N(var),'append',N(t))],orelse=[]));return reg(var)
                if f in ('reversed','any','all','ord','chr','round') and len(n.args)==1:
                    return self.op(f,self.expr(n.args[0]))
                if f=='sorted' and n.keywords:
                    vals=self.namecopy(n.args[0]);key=next((k.value for k in n.keywords if k.arg=='key'),None)
                    reverse=next((k.value for k in n.keywords if k.arg=='reverse'),cons(False))
                    arr=vals.id;i=self.fresh();j=self.fresh();iv=N(i);jv=N(j);item=self.fresh();previous=sub(vals,ast.BinOp(jv,ast.Sub(),cons(1)))
                    kexpr=lambda v:Rename({key.args.args[0].arg:v.id}).visit(copy.deepcopy(key.body)) if isinstance(key,ast.Lambda) else v
                    prev=self.fresh();left=kexpr(N(prev));right=kexpr(N(item))
                    comp=ast.IfExp(reverse,cmp(left,ast.Lt(),right),cmp(left,ast.Gt(),right))
                    loopbody=[ass(prev,previous),if_(ast.UnaryOp(ast.Not(),comp),[ast.Break()]),ass(sub(vals,jv),N(prev)),ast.AugAssign(jv,ast.Sub(),cons(1))]
                    body=[ass(item,sub(vals,iv)),ass(j,iv),ast.While(test=cmp(jv,ast.Gt(),cons(0)),body=loopbody,orelse=[]),ass(sub(vals,jv),N(item))]
                    self.st(ast.For(target=iv,iter=C('range',cons(1),C('len',vals)),body=body,orelse=[]));return reg(arr)
                if f in self.funcs and f not in self.callpath:
                    fn=self.funcs[f]
                    if len(self.callpath)>5:fail(n)
                    args=fn.args.args
                    if n.keywords or len(n.args)!=len(args):fail(n)
                    locals_={x.id for body in fn.body for x in ast.walk(body) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}|{v.arg for v in args}
                    ids={k:self.fresh() for k in locals_};ren=Rename(ids)
                    for tok,v in zip(args,n.args):self.st(ass(ids[tok.arg],v))
                    res=self.temp();end=self.label();self.ret.append((res,end));self.callpath.append(f)
                    for st in fn.body:self.st(ren.visit(copy.deepcopy(st)))
                    self.callpath.pop();self.ret.pop();self.emit('label',end);return res
            if isinstance(n.func,ast.Attribute):
                f=n.func.attr;obj=n.func.value
                if f=='pop' and len(n.args)<=2:
                    key=n.args[0] if n.args else cons(-1)
                    res=self.keep(self.expr(method(obj,'get',*n.args)) if len(n.args)==2 else self.expr(sub(obj,key)))
                    self.assign(sub(obj,key),lit(None),'delete');return res
                if f=='setdefault' and len(n.args)==2:
                    k,v=n.args;self.st(if_(cmp(k,ast.NotIn(),obj),[ass(sub(obj,k),v)]));return self.expr(sub(obj,k))
                if f in ['items','index','find','startswith','endswith','replace','split','join','lower','upper','strip','isdigit','isalnum','isalpha','count']:
                    return self.op('method_'+f,self.expr(obj),*(self.expr(x) for x in n.args))
        return super().expr(n)
    def st(self,n):
        if isinstance(n,ast.FunctionDef):return
        if isinstance(n,ast.Return) and self.ret:
            r,l=self.ret[-1];v=self.expr(n.value) if n.value else lit(None);self.emit('mov',r[1],v);self.rel(v);self.emit('jump',l);return
        if isinstance(n,ast.Assign) and (len(n.targets)>1 or isinstance(n.targets[0],(ast.Tuple,ast.List))):
            v=self.namecopy(n.value)
            for t in n.targets:
                if isinstance(t,(ast.Tuple,ast.List)):
                    for i,k in enumerate(t.elts):self.st(ass(k,sub(v,cons(i))))
                else:self.st(ass(t,v))
            return
        if isinstance(n,ast.For):
            if isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id in ('enumerate','zip'):
                arrays=[self.namecopy(x) for x in (n.iter.args[:1] if n.iter.func.id=='enumerate' else n.iter.args)]
                i=N(self.fresh());limit=C('len',arrays[0]) if len(arrays)==1 else C('min',*[C('len',x) for x in arrays])
                row=[i if len(n.iter.args)==1 else ast.BinOp(i,ast.Add(),n.iter.args[1]),sub(arrays[0],i)] if n.iter.func.id=='enumerate' else [sub(x,i) for x in arrays]
                self.st(ast.For(target=i,iter=C('range',limit),body=[ass(n.target,ast.List(row,ast.Load())),*n.body],orelse=n.orelse));return
            if isinstance(n.target,(ast.Tuple,ast.List)):
                v=N(self.fresh());self.st(ast.For(target=v,iter=n.iter,body=[ass(n.target,v),*n.body],orelse=n.orelse));return
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute):
            call=n.value;k=call.func.attr;obj=call.func.value;args=call.args
            if k=='sort':
                c=C('sorted',obj);c.keywords=call.keywords;self.st(ass(obj,c));return
            if k=='extend' and len(args)==1:self.st(ass(obj,ast.BinOp(obj,ast.Add(),args[0])));return
            if k=='add' and len(args)==1:self.st(if_(cmp(args[0],ast.NotIn(),obj),[action(obj,'append',args[0])]));return
            if k=='reverse':self.st(ass(obj,C('reversed',obj)));return
            if k=='insert' and len(args)==2:
                v=self.op('insert',self.expr(obj),self.expr(args[0]),self.expr(args[1]));self.assign(obj,v);return
            if k=='setdefault':self.rel(self.expr(call));return
        super().st(n)
def xs(op,aa):
    A=[ir.sr(x) for x in aa];V=[ir.sv(a) for a in A];a,b,c=(A+["'null'"]*3)[:3];u,v,w=(V+['NULL']*3)[:3]
    q=ir.qt;sb=ir.sb
    at="("+a+" -> ('$['||e.key||']'))"
    if op=='slice':
        size="(CASE json_type("+a+") WHEN 'array' THEN json_array_length("+a+") ELSE length("+u+") END)"
        ix=lambda val,deflt: 'CASE WHEN '+val+' IS NULL THEN '+deflt+' WHEN '+val+'<0 THEN max(0,'+size+'+'+val+') ELSE min('+size+','+val+') END'
        l,h=ix(v,'0'),ix(w,size)
        return '(CASE json_type('+a+") WHEN 'text' THEN "+q('substr('+u+',('+l+')+1,max(0,('+h+')-('+l+')))')+' ELSE '+ir.arr_j('SELECT '+at+' AS val FROM json_each('+a+') e WHERE e.key>=('+l+') AND e.key<('+h+') ORDER BY e.key')+' END)'
    if op=='type_dict' or op=='type_list' or op=='type_str' or op=='type_int' or op=='type_bool':
        types={'type_dict':"('object')",'type_list':"('array')",'type_str':"('text')",'type_int':"('integer','true','false')",'type_bool':"('true','false')"}
        return sb('json_type('+a+') IN '+types[op])
    if op=='method_items':return ir.arr_j("SELECT json_array(e.key,json("+a+" -> ('$.'||json_quote(e.key)))) AS val FROM json_each("+a+") e")
    if op in ('reversed','unique'):
        return ir.arr_j('SELECT '+at+' AS val FROM json_each('+a+') e '+('ORDER BY e.key DESC' if op=='reversed' else 'GROUP BY val ORDER BY min(e.key)'))
    if op in ('any','all'):
        exists='EXISTS(SELECT 1 FROM json_each('+a+') e WHERE '+('NOT ' if op=='all' else '')+ir.truth(at)+')'
        return sb(('NOT ' if op=='all' else '')+exists)
    if op=='ord':return q('unicode('+u+')')
    if op=='chr':return q('char('+u+')')
    if op=='round':return q('CAST(round('+u+') AS INTEGER)')
    if op in ('method_lower','method_upper','method_strip'):
        return q({'method_lower':'lower','method_upper':'upper','method_strip':'trim'}[op]+'('+','.join(V)+')')
    if op=='method_startswith':return sb('substr('+u+',1,length('+v+'))='+v)
    if op=='method_endswith':return sb("("+v+"='' OR substr("+u+',-length('+v+'))='+v+')')
    if op=='method_replace' and len(A)==3:return q('replace('+u+','+v+','+w+')')
    if op=='method_index':return q('coalesce((SELECT min(e.key) FROM json_each('+a+') e WHERE e.value IS '+v+'),-1)')
    if op=='method_find':
        start=w if len(A)>2 else '0'
        j='instr(substr('+u+',('+start+')+1),'+v+')';return q('CASE WHEN '+j+'=0 THEN -1 ELSE '+j+'-1+('+start+') END')
    if op=='method_join':return q('(SELECT coalesce(group_concat(value,'+u+"),'') FROM json_each("+b+'))')
    if op=='method_split' and len(A)==2:
        return "(WITH RECURSIVE spl(s,x) AS (SELECT "+u+"||"+v+",NULL UNION ALL SELECT substr(s,instr(s,"+v+")+length("+v+")),substr(s,1,instr(s,"+v+")-1) FROM spl WHERE length(s)>0) SELECT json_group_array(x) FROM spl WHERE x IS NOT NULL)"
    if op in ('method_isdigit','method_isalpha','method_isalnum'):
        cls={'method_isdigit':'0-9','method_isalpha':'A-Za-z','method_isalnum':'A-Za-z0-9'}[op];return sb("length("+u+")>0 AND "+u+" NOT GLOB '*[^"+cls+"]*'")
    if op=='method_count':return q('(SELECT count(*) FROM json_each('+a+') e WHERE e.value IS '+v+')')
    if op=='index':
        pre=olds(op,aa)
        return "(CASE WHEN json_type("+a+")='text' THEN "+q('substr('+u+','+v+'+1+('+v+'<0)*length('+u+'),1)')+' ELSE '+pre+' END)'
    if op=='iterok':return sb(u+"<CASE json_type("+b+") WHEN 'text' THEN length("+v+') ELSE (SELECT count(*) FROM json_each('+b+')) END')
    if op=='iteritem':return "(CASE WHEN json_type("+a+")='text' THEN "+q('substr('+u+','+v+'+1,1)')+' ELSE '+olds(op,aa)+' END)'
    if op=='insert':
        ix='(CASE WHEN '+v+'<0 THEN max(0,json_array_length('+a+')+'+v+') ELSE min(json_array_length('+a+'),'+v+') END)'
        return ir.arr_j('SELECT val FROM (SELECT '+at+' AS val, 2*e.key+1 AS pos FROM json_each('+a+') e UNION ALL SELECT '+c+',2*'+ix+') ORDER BY pos')
    return olds(op,aa)
def xj(op,aa):
    A=[ir.jr(x) for x in aa];a,b,c=(A+['null']*3)[:3]
    if op=='slice':return '('+a+')['+b+':'+c+']'
    if op.startswith('type_'):return '(('+a+'|type)=='+ir.J({'dict':'object','list':'array','int':'number','str':'string','bool':'boolean'}[op[5:]])+')'
    if op=='method_items':return '('+a+'|to_entries|map([.key,.value]))'
    if op=='unique':return '('+a+' | reduce .[] as $t ([]; if index($t)==null then .+[$t] else . end))'
    if op=='reversed':return '('+a+'|reverse)'
    if op in ('any','all'):return '('+a+'|'+op+'(.[];truth))'
    if op=='ord':return '('+a+'|explode[0])'
    if op=='chr':return '(['+a+']|implode)'
    if op=='round':return '('+a+'|round)'
    if op in ('method_lower','method_upper'):return '('+a+'|'+('ascii_downcase' if op.endswith('lower') else 'ascii_upcase')+')'
    if op in ('method_startswith','method_endswith','method_split','method_index'):return '('+b+' as $k | '+a+' | '+op[7:]+'($k))'
    if op=='method_join':return '('+a+' as $k | '+b+' | join($k))'
    if op=='method_replace' and len(A)==3:return '('+b+' as $from | '+c+' as $to | '+a+' | split($from) | join($to))'
    if op=='method_find':return '('+b+' as $k | '+(c if len(A)>2 else '0')+' as $off | '+a+' | .[$off:] | index($k) | if .==null then -1 else .+$off end)'
    if op=='method_strip' and len(A)==1:return '('+a+' | gsub("^\\\\s+|\\\\s+$";""))'
    if op in ('method_isdigit','method_isalpha','method_isalnum'):
        cls={'method_isdigit':'0-9','method_isalpha':'A-Za-z','method_isalnum':'A-Za-z0-9'}[op];return '('+a+'|test("^['+cls+']+$"))'
    if op=='method_count':return '('+b+' as $k | '+a+' | map(select(.==$k)) | length)'
    if op=='insert':return '('+a+' as $arr | '+b+' as $i | '+c+' as $v | $arr[:$i]+[$v]+$arr[$i:])'
    if op=='index':return '(if ('+a+'|type)=="string" then '+b+' as $idx | '+a+' | .[$idx:(if $idx== -1 then length else $idx+1 end)] else ('+a+')['+b+'] end)'
    return oldj(op,aa)
def patch():
    ir.Compiler=Extended;ir.sop=xs;ir.jop=xj
    orig=ir.extract
    def new(code):
        tree=ast.parse(code);Extended.functions={x.name:x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name not in ('evaluate','cases')}
        return orig(code)
    return new
