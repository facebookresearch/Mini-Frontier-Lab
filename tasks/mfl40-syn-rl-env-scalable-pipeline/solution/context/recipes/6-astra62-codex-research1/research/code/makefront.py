"""Lower a flat, Python-shaped build-policy notation to the word-vector Make intermediate representation."""
import ast
def transform(src):
    t=ast.parse(src);doc=ast.get_docstring(t,clean=False) or '';fs={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)};fn=fs['policy']
    alias={'vector':'words','joinword':'cat','field':'cfg','lookup':'map','first':'head','rest':'tail','dedup':'uniq','difference':'without','intersect':'only','prefix_each':'prefix','suffix_each':'suffix','choose':'ifelse'}
    def bare(n):return n.value if isinstance(n,ast.Constant) and isinstance(n.value,str) else n.id if isinstance(n,ast.Name) else None
    def exp(n):
        if isinstance(n,ast.Constant):
            if isinstance(n.value,str):return n.value
            if isinstance(n.value,int):return str(n.value)
        if isinstance(n,(ast.List,ast.Tuple)):return ['words',*[exp(v) for v in n.elts]]
        if isinstance(n,ast.Name):return '$'+n.id
        if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Add):return ['words',exp(n.left),exp(n.right)]
        if isinstance(n,ast.IfExp):return ['ifelse',cond(n.test),exp(n.body),exp(n.orelse)]
        if isinstance(n,ast.Subscript):
            if isinstance(n.value,ast.Name):
                if n.value.id in ('cfg','job'):return ['cfg',exp(n.slice)]
                if isinstance(n.slice,ast.Constant) and n.slice.value==0:return ['head',exp(n.value)]
                return ['map',n.value.id,exp(n.slice)]
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name):
            op=alias.get(n.func.id,n.func.id)
            if op=='map':return [op,bare(n.args[0]),exp(n.args[1])]
            if op=='ifelse':return [op,cond(n.args[0]),exp(n.args[1]),exp(n.args[2])]
            return [op,*[exp(z) for z in n.args]]
        raise ValueError('unsupported expression '+ast.unparse(n)[:150])
    def cond(n):
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.Not):return ['not',cond(n.operand)]
        if isinstance(n,ast.BoolOp):return ['and' if isinstance(n.op,ast.And) else 'or',*[cond(e) for e in n.values]]
        if isinstance(n,ast.Compare) and len(n.ops)==1:
            op={ast.Eq:'eq',ast.NotEq:'ne',ast.In:'member',ast.NotIn:'notin'}.get(type(n.ops[0]))
            if op:return ['not',['member',exp(n.left),exp(n.comparators[0])]] if op=='notin' else [op,exp(n.left),exp(n.comparators[0])]
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('startswith','endswith'):
            return [n.func.attr[:-4],exp(n.func.value),exp(n.args[0])]
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('any','member','shorter','starts','ends','eq','ne'):return [n.func.id,*[exp(x) for x in n.args]]
        return ['any',exp(n)]
    def stmts(ns):
        res=[]
        for n in ns:
            if isinstance(n,ast.Assign) and len(n.targets)==1:
                u=n.targets[0]
                if isinstance(u,ast.Name):
                    if isinstance(n.value,ast.Dict) and not n.value.keys:continue
                    res.append(['set',u.id,exp(n.value)]);continue
                if isinstance(u,ast.Subscript) and isinstance(u.value,ast.Name):res.append(['put',u.value.id,exp(u.slice),exp(n.value)]);continue
            if isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and isinstance(n.op,ast.Add):res.append(['add',n.target.id,exp(n.value)]);continue
            if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call):
                k=n.value;f=k.func
                if isinstance(f,ast.Name) and f.id=='emit':res.append(['emit',exp(k.args[0])]);continue
                if isinstance(f,ast.Name) and f.id in ('put','store'):res.append(['put',bare(k.args[0]),exp(k.args[1]),exp(k.args[2])]);continue
                if isinstance(f,ast.Attribute) and isinstance(f.value,ast.Name) and f.attr in ('append','extend'):res.append(['add',f.value.id,exp(k.args[0])]);continue
            if isinstance(n,ast.If):res.append(['if',cond(n.test),stmts(n.body),stmts(n.orelse)] if n.orelse else ['if',cond(n.test),stmts(n.body)]);continue
            if isinstance(n,ast.While) and not n.orelse:res.append(['while',cond(n.test),stmts(n.body)]);continue
            if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and not n.orelse:res.append(['for',n.target.id,exp(n.iter),stmts(n.body)]);continue
            if isinstance(n,ast.Return):
                if n.value:res.append(['emit',exp(n.value)])
                if n is not fn.body[-1]:raise ValueError('only final return permitted')
                continue
            if isinstance(n,ast.Pass) or isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant):continue
            raise ValueError('unsupported statement '+ast.unparse(n)[:180])
        return res
    plan=stmts(fn.body);out=repr(doc)+'\nPLAN = '+repr(plan)+'\n'+'\n'.join(ast.unparse(n) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom)))+'\n'+ast.get_source_segment(src,fs['cases'])+'\n';return out
