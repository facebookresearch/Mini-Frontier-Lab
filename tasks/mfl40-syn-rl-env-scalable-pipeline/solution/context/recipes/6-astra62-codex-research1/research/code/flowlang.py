"""Turn an authored, bounded procedural specification into ordinary executable Python."""
import ast,copy,re
from ircompiler import Compiler
class FlowError(ValueError):pass
def ident(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',s) or s.startswith('__'):raise FlowError('bad identifier: '+str(s)[:50])
    import keyword
    return '_v_'+s if keyword.iskeyword(s) else s
def ex(x):
    if not isinstance(x,list):
        if isinstance(x,str) and x.startswith('$'):return ident(x[1:])
        if isinstance(x,(dict,float)):raise FlowError('literal object/float in expression (use lit for objects)')
        return repr(x)
    if not x:raise FlowError('empty expression (use list)')
    op,*a=x
    if op=='lit':return repr(a[0])
    if op=='list':return '['+', '.join(map(ex,a))+']'
    if op=='obj':
        if len(a)%2:raise FlowError('odd number of object fields')
        return '{'+', '.join(ex(a[i])+': '+ex(a[i+1]) for i in range(0,len(a),2))+'}'
    if op=='at' and len(a)>2:return ex(['at',['at',*a[:-1]],a[-1]])
    if op=='string':return ex(['str',*a])
    if op=='at' and len(a)==2:return '('+ex(a[0])+')['+ex(a[1])+']'
    if op=='get' and len(a) in (2,3):return '('+ex(a[0])+').get('+', '.join(map(ex,a[1:]))+')'
    if op in ['+','-','*','//','%','==','!=','<','<=','>','>=','in','not in','and','or','&','|','^','<<','>>'] and len(a)>=2:return '('+(' '+op+' ').join(map(ex,a))+')'
    if op=='ifelse' and len(a)==3:return '('+ex(a[1])+' if '+ex(a[0])+' else '+ex(a[2])+')'
    if op in ('not','neg') and len(a)==1:return '('+('not ' if op=='not' else '-')+ex(a[0])+')'
    if op in ('len','sum','str','int','min','max','abs','sorted'):return op+'('+', '.join(map(ex,a))+')'
    if op in ('keys','values') and len(a)==1:return 'list(('+ex(a[0])+').'+op+'())'
    # concise native XML tree helpers lower to ordinary dict accesses/literals.
    if op in ('tag','attrs','kids','text') and len(a)==1:return '('+ex(a[0])+')['+repr({'kids':'children'}.get(op,op))+']'
    if op=='attr' and len(a) in (2,3):return '('+ex(a[0])+")['attrs'].get("+ex(a[1])+', '+(ex(a[2]) if len(a)==3 else "''")+')'
    if op=='node' and len(a)==4:return ex(['obj','tag',a[0],'attrs',a[1],'text',a[2],'children',a[3]])
    raise FlowError('unsupported expression '+str(x)[:160])
def target(t):
    if isinstance(t,str):return ident(t.lstrip('$'))
    if isinstance(t,list) and t and t[0] in ('tag','attrs','kids','text') and len(t)==2:return ex(['at',t[1],{'kids':'children'}.get(t[0],t[0])])
    if isinstance(t,list) and t and t[0]=='get' and len(t)>=3:return ex(['at',t[1],t[2]])
    if isinstance(t,list) and t and t[0]=='at':return ex(t)
    raise FlowError('bad target '+str(t)[:120])
def lines(stmts,indent=1):
    if not isinstance(stmts,list):raise FlowError('not a block')
    if stmts and isinstance(stmts[0],str):stmts=[stmts]
    out=[];pad='    '*indent
    if not stmts:return [pad+'pass']
    for st in stmts:
        if not isinstance(st,list) or not st:raise FlowError('malformed statement')
        op,*a=st
        if op=='for' and len(a)==3 and isinstance(a[1],list) and a[1][:1]==['range']:
            bounds=a[1][1:];bounds=bounds[1:] if bounds[:1]==[''] else bounds
            if len(bounds)==1:bounds=[0,*bounds]
            op='range';a=[a[0],*bounds,a[2]]
        if op=='set' and len(a)==2:out.append(pad+target(a[0])+' = clone('+ex(a[1])+')')
        elif op=='append' and len(a)==2:out.append(pad+target(a[0])+'.append(clone('+ex(a[1])+'))')
        elif op=='delete' and len(a)==1:out.append(pad+'del '+target(a[0]))
        elif op in ('if','while') and len(a) in (2,3):
            out.append(pad+op+' '+ex(a[0])+':');out+=lines(a[1],indent+1)
            if len(a)==3:out.append(pad+'else:');out+=lines(a[2],indent+1)
        elif op=='for' and len(a)==3:
            out.append(pad+'for '+ident(a[0].lstrip('$'))+' in clone('+ex(a[1])+'):');out+=lines(a[2],indent+1)
        elif op=='range' and len(a) in (4,5):
            out.append(pad+'for '+ident(a[0].lstrip('$'))+' in range('+', '.join(map(ex,a[1:-1]))+'):');out+=lines(a[-1],indent+1)
        elif op in ('continue','break') and not a:out.append(pad+op)
        elif op=='return' and len(a)==1:out.append(pad+'return '+ex(a[0]))
        else:raise FlowError('unsupported statement '+str(st)[:180])
    return out
class ClearClone(ast.NodeTransformer):
    def visit_Call(self,n):
        if isinstance(n.func,ast.Name) and n.func.id=='clone':return self.visit(n.args[0])
        return self.generic_visit(n)
def unpack(src,normalizer=None):
    t=ast.parse(src);doc=ast.get_docstring(t,clean=False) or ''
    if len(doc)<150:raise FlowError('missing issue docstring')
    flow=next(ast.literal_eval(n.value) for n in t.body if isinstance(n,ast.Assign) and any(getattr(t,'id','')=='FLOW' for t in n.targets))
    case=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='cases')
    if normalizer:flow=normalizer(flow)
    ev='def evaluate(job):\n'+'\n'.join(lines(flow))+'\n'
    fn=ClearClone().visit(ast.parse(ev).body[0]);ast.fix_missing_locations(fn);comp=Compiler(fn)
    if len(comp.i)<32:raise FlowError('transformation is too trivial')
    model=repr(doc)+'\nfrom copy import deepcopy as clone\n\n'+ev
    imports='\n'.join(ast.unparse(n) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom)) and '__future__' not in ast.unparse(n))
    cases=imports+'\n'+ast.get_source_segment(src,case)+'\n'
    return doc,model,comp,cases
