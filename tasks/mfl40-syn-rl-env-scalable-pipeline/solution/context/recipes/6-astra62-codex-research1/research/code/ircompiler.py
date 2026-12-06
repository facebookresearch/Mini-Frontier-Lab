"""Specialize a bounded Python data transform into a native SQL recursive view or jq filter."""
import ast,json,itertools,re,copy
class Unsupported(ValueError):pass
def fail(n):raise Unsupported('unsupported syntax: '+ast.unparse(n)[:145])
def lit(v):return ('lit',v)
def reg(v):return ('reg',v)
class Compiler:
    def __init__(self,fn):
        self.i=[];self.num=0;self.free=[];self.labs={};self.lin=0;self.loop=[]
        self.emit('label','start')
        for n in fn.body:self.st(n)
        self.emit('return',lit(None))
        pos=0
        for ins in self.i:
            if ins[0]=='label':self.labs[ins[1]]=pos
            else:pos+=1
        self.i=[t for t in self.i if t[0]!='label']
        if len(self.i)>1100:raise Unsupported('over 1100 instructions')
    def emit(self,*i):self.i.append(i)
    def label(self):
        self.lin+=1;return 'L'+str(self.lin)
    def temp(self):
        if self.free:return self.free.pop()
        self.num+=1;return reg('~'+str(self.num))
    def rel(self,*args):
        for a in args:
            if a[0]=='reg' and a[1].startswith('~') and a not in self.free:self.free.append(a)
    def op(self,name,*args):
        out=self.temp();self.emit('calc',out[1],name,args);self.rel(*args);return out
    def expr(self,n):
        if isinstance(n,ast.Constant):
            if type(n.value) not in (int,str,bool,type(None)):fail(n)
            return lit(n.value)
        if isinstance(n,ast.Name):return reg(n.id)
        if isinstance(n,ast.List):return self.op('array',*(self.expr(t) for t in n.elts))
        if isinstance(n,ast.Dict):return self.op('dict',*(self.expr(t) for pair in zip(n.keys,n.values) for t in pair))
        if isinstance(n,ast.Subscript):return self.op('index',self.expr(n.value),self.expr(n.slice))
        if isinstance(n,ast.BinOp):return self.op(type(n.op).__name__,self.expr(n.left),self.expr(n.right))
        if isinstance(n,ast.UnaryOp):return self.op(type(n.op).__name__,self.expr(n.operand))
        if isinstance(n,ast.BoolOp):
            res=self.temp();end=self.label()
            for i,v in enumerate(n.values):
                x=self.expr(v);self.emit('mov',res[1],x);self.rel(x)
                if i<len(n.values)-1:self.emit('branch',res,end,isinstance(n.op,ast.Or))
            self.emit('label',end);return res
        if isinstance(n,ast.IfExp):
            x=self.expr(n.test);els=self.label();end=self.label();res=self.temp()
            self.emit('branch',x,els,False);self.rel(x)
            a=self.expr(n.body);self.emit('mov',res[1],a);self.rel(a);self.emit('jump',end);self.emit('label',els)
            b=self.expr(n.orelse);self.emit('mov',res[1],b);self.rel(b);self.emit('label',end);return res
        if isinstance(n,ast.Compare):
            if len(n.ops)>1:
                vs=[n.left]+n.comparators
                return self.expr(ast.BoolOp(ast.And(),[ast.Compare(a,[op],[b]) for a,op,b in zip(vs,n.ops,vs[1:])]))
            return self.op(type(n.ops[0]).__name__,self.expr(n.left),self.expr(n.comparators[0]))
        if isinstance(n,ast.Call) and not n.keywords:
            if isinstance(n.func,ast.Name) and n.func.id in ('len','sum','abs','min','max','str','int','bool','sorted','list','dict'):
                return self.op(n.func.id,*(self.expr(t) for t in n.args))
            if isinstance(n.func,ast.Attribute) and n.func.attr in ('keys','values','get','copy'):
                return self.op(n.func.attr,self.expr(n.func.value),*(self.expr(t) for t in n.args))
        fail(n)
    def path(self,n):
        if isinstance(n,ast.Name):return n.id,[]
        if isinstance(n,ast.Subscript):
            r,p=self.path(n.value);p.append(self.expr(n.slice));return r,p
        fail(n)
    def assign(self,t,x,how='set'):
        root,inds=self.path(t)
        self.emit('write',how,root,tuple(inds),x);self.rel(*inds,x)
    def st(self,n):
        if isinstance(n,(ast.Assign,ast.AnnAssign)):
            targets=n.targets if isinstance(n,ast.Assign) else [n.target]
            if len(targets)!=1:fail(n)
            self.assign(targets[0],self.expr(n.value));return
        if isinstance(n,ast.AugAssign):
            v=self.op(type(n.op).__name__,self.expr(n.target),self.expr(n.value));self.assign(n.target,v);return
        if isinstance(n,ast.If):
            a=self.expr(n.test);e=self.label();z=self.label();self.emit('branch',a,e,False);self.rel(a)
            for t in n.body:self.st(t)
            self.emit('jump',z);self.emit('label',e)
            for t in n.orelse:self.st(t)
            self.emit('label',z);return
        if isinstance(n,(ast.For,ast.While)) and not n.orelse:
            test=self.label();inc=self.label();end=self.label();self.loop.append((inc,end))
            if isinstance(n,ast.For):
                if not isinstance(n.target,ast.Name):fail(n)
                idx=self.temp();sequence=self.temp();step=self.temp()
                isrange=isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range'
                if isrange:
                    args=[self.expr(t) for t in n.iter.args]
                    if len(args)==1:args.insert(0,lit(0))
                    if len(args)==2:args.append(lit(1))
                    if len(args)!=3:fail(n)
                    for r,x in zip([idx,sequence,step],args):self.emit('mov',r[1],x)
                    self.rel(*args)
                else:
                    x=self.expr(n.iter);self.emit('mov',sequence[1],x);self.rel(x);self.emit('mov',idx[1],lit(0));self.emit('mov',step[1],lit(1))
                self.emit('label',test)
                c=self.temp();self.emit('calc',c[1],'rangeok' if isrange else 'iterok',(idx,sequence,step))
                self.emit('branch',c,end,False);self.rel(c)
                if isrange:self.emit('mov',n.target.id,idx)
                else:self.emit('calc',n.target.id,'iteritem',(sequence,idx))
            else:
                self.emit('label',test);c=self.expr(n.test);self.emit('branch',c,end,False);self.rel(c)
            for t in n.body:self.st(t)
            self.emit('label',inc)
            if isinstance(n,ast.For):self.emit('calc',idx[1],'Add',(idx,step));self.rel(idx,sequence,step)
            self.emit('jump',test);self.emit('label',end);self.loop.pop();return
        if isinstance(n,ast.Break):self.emit('jump',self.loop[-1][1]);return
        if isinstance(n,ast.Continue):self.emit('jump',self.loop[-1][0]);return
        if isinstance(n,ast.Return):
            x=self.expr(n.value) if n.value else lit(None);self.emit('return',x);self.rel(x);return
        if isinstance(n,ast.Delete):
            for t in n.targets:self.assign(t,lit(None),'delete')
            return
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) or isinstance(n,ast.Pass):return
        if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute):
            fn=n.value.func
            if fn.attr=='append' and len(n.value.args)==1:self.assign(fn.value,self.expr(n.value.args[0]),'append');return
            if fn.attr=='pop' and len(n.value.args)<=1:
                k=n.value.args[0] if n.value.args else ast.Constant(-1)
                self.assign(ast.Subscript(fn.value,k,ast.Store()),lit(None),'delete');return
        fail(n)
def Q(s):return "'"+s.replace("'","''")+"'"
def J(v):return json.dumps(v,ensure_ascii=True,separators=(',',':'),allow_nan=False)
def sr(x):
    return Q(J(x[1])) if x[0]=='lit' else "(st -> "+Q('$.'+J(x[1]))+")"
def sv(x):return "json_extract("+x+",'$')"
def qt(x):return 'json_quote('+x+')'
def truth(x):
    return "(CASE json_type("+x+") WHEN 'null' THEN 0 WHEN 'false' THEN 0 WHEN 'true' THEN 1 WHEN 'integer' THEN "+sv(x)+"<>0 WHEN 'text' THEN length("+sv(x)+")<>0 ELSE "+x+" NOT IN ('{}','[]') END)"
def part(x):
    v=sv(x)
    return "(CASE WHEN json_type("+x+")='integer' THEN CASE WHEN "+v+"<0 THEN '[#-'||(-"+v+")||']' ELSE '['||"+v+"||']' END ELSE '.'||json_quote("+v+") END)"
def arr_j(x):
    # json_each.atom can lose boolean types: use -> on the original at each integer key.
    return "(SELECT coalesce(json_group_array(json(val)),'[]') FROM ("+x+"))"
def sb(b):return "(CASE WHEN "+b+" THEN 'true' ELSE 'false' END)"
def sop(op,aa):
    A=[sr(x) for x in aa];V=[sv(a) for a in A];a,b,c=(A+["'null'"]*3)[:3];u,v,w=(V+['NULL']*3)[:3]
    if op=='array':return 'json_array('+','.join('json('+a+')' for a in A)+')'
    if op=='dict' and not A:return "'{}'"
    if op=='dict' and len(A)==1:return a
    if op=='dict':return 'json_object('+','.join(i for k in range(0,len(A),2) for i in (V[k],'json('+A[k+1]+')'))+')'
    if op in ('index','get'):return "coalesce(("+a+" -> ('$'||"+part(b)+")),"+(c if len(A)>2 else "'null'")+")"
    if op=='Add':return "(CASE json_type("+a+") WHEN 'text' THEN "+qt(u+'||'+v)+" WHEN 'array' THEN substr("+a+",1,length("+a+")-1)||CASE WHEN "+a+"='[]' OR "+b+"='[]' THEN '' ELSE ',' END||substr("+b+",2) ELSE "+qt(u+'+'+v)+' END)'
    if op in ['Sub','Mult','BitAnd','BitOr','LShift','RShift']:
        sym={'Sub':'-','Mult':'*','BitAnd':'&','BitOr':'|','LShift':'<<','RShift':'>>'}[op];return qt(u+sym+v)
    if op=='BitXor':return qt('('+u+'|'+v+')-('+u+'&'+v+')')
    if op=='FloorDiv':return qt('('+u+'/'+v+')-CASE WHEN '+u+'%'+v+'<0 THEN 1 ELSE 0 END')
    if op=='Mod':return qt('('+u+'%'+v+'+'+v+')%'+v)
    if op in ('UAdd','copy'):return a
    if op=='USub':return qt('(-'+u+')')
    if op=='Invert':return qt('(~'+u+')')
    if op in ('Eq','NotEq','Is','IsNot','Lt','LtE','Gt','GtE'):
        sym={'Eq':' IS ','NotEq':' IS NOT ','Is':' IS ','IsNot':' IS NOT ','Lt':' < ','LtE':' <= ','Gt':' > ','GtE':' >= '}[op]
        return sb(u+sym+v)
    if op in ('In','NotIn'):
        yes="(CASE json_type("+b+") WHEN 'object' THEN EXISTS(SELECT 1 FROM json_each("+b+") AS e WHERE e.key="+u+") WHEN 'text' THEN instr("+v+","+u+")>0 ELSE EXISTS(SELECT 1 FROM json_each("+b+") AS e WHERE e.value IS "+u+") END)"
        return sb(('NOT ' if op=='NotIn' else '')+yes)
    if op in ('Not','bool'):return sb(('NOT ' if op=='Not' else '')+truth(a))
    if op=='len':return qt("CASE json_type("+a+") WHEN 'array' THEN json_array_length("+a+") WHEN 'text' THEN length("+u+") ELSE (SELECT count(*) FROM json_each("+a+")) END")
    if op in ('min','max'):
        return qt(op+'('+','.join(V)+')') if len(V)>1 else qt('(SELECT '+op+'(value) FROM json_each('+a+'))')
    if op=='sum':return qt('(SELECT coalesce(sum(value),0) FROM json_each('+a+'))')
    if op=='abs':return qt('abs('+u+')')
    if op=='int':return qt('CAST('+u+' AS INTEGER)')
    if op=='str':return qt('CAST('+u+' AS TEXT)')
    if op=='keys':return '(SELECT json_group_array(key) FROM json_each('+a+'))'
    if op in ('values','sorted'):
        sel="SELECT ("+a+" -> ('$'||CASE WHEN typeof(e.key)='integer' THEN '['||e.key||']' ELSE '.'||json_quote(e.key) END)) AS val FROM json_each("+a+") AS e"
        if op=='sorted':sel+=' ORDER BY e.value'
        return arr_j(sel)
    if op=='list':return a if A else "'[]'"
    if op=='iterok':return sb(u+' < (SELECT count(*) FROM json_each('+b+'))')
    if op=='iteritem':return "(CASE json_type("+a+") WHEN 'object' THEN (SELECT json_group_array(key) FROM json_each("+a+")) -> ('$['||"+v+"||']') ELSE "+a+" -> ('$['||"+v+"||']') END)"
    if op=='rangeok':return sb('(('+w+' > 0 AND '+u+' < '+v+') OR ('+w+' < 0 AND '+u+' > '+v+'))')
    raise Unsupported(op)
def sql(comp):
    loc="st";pc=[];updates=[]
    for i,ins in enumerate(comp.i):
        op,*ns=ins
        if op=='jump':pc.append((i,str(comp.labs[ns[0]])))
        elif op=='branch':
            x,l,yes=ns;b=truth(sr(x));pc.append((i,'CASE WHEN '+('' if yes else 'NOT ')+b+' THEN '+str(comp.labs[l])+' ELSE '+str(i+1)+' END'))
        elif op=='return':pc.append((i,'-1'));updates.append((i,"json_set(st,'$.result',json("+sr(ns[0])+'))'))
        elif op in ('mov','calc'):
            name=ns[0];v=sr(ns[1]) if op=='mov' else sop(ns[1],ns[2]);updates.append((i,'json_set(st,'+Q('$.'+J(name))+',json('+v+'))'))
        elif op=='write':
            how,name,path,x=ns;pa=Q('$.'+J(name))+''.join('||'+part(sr(k)) for k in path)
            if how=='append':pa+="||'[#]'"
            val='json_remove(st,'+pa+')' if how=='delete' else 'json_set(st,'+pa+',json('+sr(x)+'))'
            updates.append((i,val))
    case=lambda rows,else_: 'CASE pc\n'+''.join(' WHEN '+str(i)+' THEN '+s+'\n' for i,s in rows)+' ELSE '+else_+' END' if rows else else_
    return ('-- Execute the specialized transform as a recursive walk over each document.\nCREATE VIEW report(id, result) AS\nWITH RECURSIVE run(id,pc,st) AS (\n SELECT id,0,json_object(\'job\',json(payload)) FROM requests\n UNION ALL\n SELECT id,\n'+case(pc,'pc+1')+',\n'+case(updates,'st')+'\n FROM run WHERE pc>=0\n)\nSELECT id,(st -> \'$.result\') FROM run WHERE pc=-1;\n')
def jr(x):return J(x[1]) if x[0]=='lit' else '.v['+J(x[1])+']'
JQLIB=r"""
def truth: if type=="array" or type=="object" or type=="string" then length!=0 else .!=null and .!=false and .!=0 end;
def bitcalc($x;$y;$mode):
  1125899906842624 as $b |
  ((($x % $b)+$b)%$b) as $a | ((($y % $b)+$b)%$b) as $d |
  reduce range(0;50) as $i (0; pow(2;$i) as $p | (($a/$p|floor)%2) as $u | (($d/$p|floor)%2) as $v |
   . + (if ($mode==0 and $u==1 and $v==1) or ($mode==1 and ($u==1 or $v==1)) or ($mode==2 and $u!=$v) then $p else 0 end)) |
  if .>=($b/2) then .-$b else . end;
"""
def jop(op,args):
    A=[jr(x) for x in args];a,b,c=(A+['null']*3)[:3]
    if op=='array':return '['+','.join(A)+']'
    if op=='dict':
        if not A:return '{}'
        if len(A)==1:return a
        return '{'+','.join('('+A[i]+'):('+A[i+1]+')' for i in range(0,len(A),2))+'}'
    if op=='index':return '('+a+')['+b+']'
    if op=='get':return '(if ('+a+'|has('+b+')) then ('+a+')['+b+'] else '+c+' end)' if args[1][0]=='lit' else '('+b+' as $k | if ('+a+'|has($k)) then ('+a+')[$k] else '+c+' end)'
    sy={'Add':'+','Sub':'-','Mult':'*','Eq':'==','NotEq':'!=','Is':'==','IsNot':'!=','Lt':'<','LtE':'<=','Gt':'>','GtE':'>='}
    if op in sy:return '('+a+' '+sy[op]+' '+b+')'
    if op in ('BitAnd','BitOr','BitXor'):return 'bitcalc('+a+';'+b+';'+str(['BitAnd','BitOr','BitXor'].index(op))+')'
    if op=='LShift':return '('+a+'*pow(2;'+b+'))'
    if op=='RShift':return '('+a+'/pow(2;'+b+')|floor)'
    if op=='FloorDiv':return '('+a+'/'+b+'|floor)'
    if op=='Mod':return '((('+a+' % '+b+')+'+b+') % '+b+')'
    if op in ('UAdd','copy'):return a
    if op=='USub':return '(-('+a+'))'
    if op=='Invert':return '(-1-('+a+'))'
    if op in ('In','NotIn'):
        out='('+a+' as $k | '+b+' | if type=="object" then has($k) elif type=="string" then contains($k) else any(.[]; .==$k) end)'
        return '('+out+'|not)' if op=='NotIn' else out
    if op in ('Not','bool'):return '('+a+'|truth'+('|not' if op=='Not' else '')+')'
    if op in ('len','sorted','keys','values','sum','int','str'):return '('+a+'|'+{'len':'length','sorted':'sort','keys':'keys_unsorted','values':'[.[]]','sum':'(add // 0)','int':'tonumber','str':'tostring'}[op]+')'
    if op in ('min','max'):return '('+(a if len(A)==1 else '['+','.join(A)+']')+'|'+op+')'
    if op=='abs':return '('+a+' | if .<0 then (-.) else . end)'
    if op=='list':return a if A else '[]'
    if op=='iterok':return '('+a+'<('+b+'|length))'
    if op=='iteritem':return '('+b+' as $i | '+a+'|if type=="object" then keys_unsorted[$i] else .[$i] end)'
    if op=='rangeok':return '(if '+c+'>0 then '+a+'<'+b+' else '+a+'>'+b+' end)'
    raise Unsupported(op)
def jq(comp):
    cases=[]
    for i,ins in enumerate(comp.i):
        op,*ns=ins;nx=str(i+1)
        if op=='jump':e='.pc='+str(comp.labs[ns[0]])
        elif op=='branch':
            x,target,yes=ns;e='.pc=(if ('+jr(x)+'|truth) then '+(str(comp.labs[target]) if yes else nx)+' else '+(nx if yes else str(comp.labs[target]))+' end)'
        elif op=='return':e='.v.result=('+jr(ns[0])+')|.pc= -1'
        elif op in ('mov','calc'):
            name=ns[0];val=jr(ns[1]) if op=='mov' else jop(ns[1],ns[2]);e='.v['+J(name)+']=('+val+')|.pc='+nx
        elif op=='write':
            how,name,path,x=ns;p='['+','.join(['"v"',J(name)]+[jr(k) for k in path])+']'
            val=jr(x);e='delpaths(['+p+'])' if how=='delete' else 'setpath('+p+';'+('(getpath('+p+')+['+val+'])' if how=='append' else val)+')'
            e+='|.pc='+nx
        cases.append('('+e+')')
    def tree(lo,hi):
        if hi-lo==1:return cases[lo]
        mid=(lo+hi)//2;return 'if .pc<'+str(mid)+' then\n'+tree(lo,mid)+'\nelse\n'+tree(mid,hi)+'\nend'
    return '# A specialized state transition for each operation of the document transform.\n'+JQLIB+'\ndef advance:\n'+tree(0,len(cases))+';\n{v:{job:.},pc:0} | until(.pc<0; advance) | .v.result\n'
def extract(code):
    t=ast.parse(code);doc=ast.get_docstring(t) or ''
    assert len(doc)>130,'need module-level issue/docstring'
    fs={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)};fn=fs['evaluate'];fixture=fs['cases']
    assert [v.arg for v in fn.args.args]==['job'],'evaluate argument must be job'
    c=Compiler(fn)
    if len(c.i)<28:raise Unsupported('trivial transform (<28 compiled operations)')
    # The value-semantic prototype copies compound assignments and loop iteration sources.
    # Keep formatting of the authored specification with the ordinary Python implementation.
    ls=code.splitlines();pub='\n'.join(ls[:fixture.lineno-1]+ls[fixture.end_lineno:])+'\n'
    return doc,pub,c
