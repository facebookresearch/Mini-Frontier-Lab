import ast,copy
def unpack(code):
    t=ast.parse(code);doc=ast.get_docstring(t) or ''
    funcs={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)}
    assert len(doc)>160 and set(['domains','terms','contribution','cases'])<=set(funcs),'missing factor programming API'
    cf=funcs['cases'];term=funcs['terms'];assert len(term.args.args)==1
    public=copy.deepcopy(t);public.body=[n for n in public.body if not isinstance(n,ast.FunctionDef) or n.name not in ('terms','cases')]
    class Scorer(ast.NodeTransformer):
        def visit_Expr(self,n):
            if isinstance(n.value,ast.Yield):
                expr=n.value.value
                if not isinstance(expr,(ast.Tuple,ast.List)) or len(expr.elts)!=3:raise ValueError('yield must contain (scope, tag, payload)')
                scope,tag,payload=expr.elts
                vals=f'[_decision_vector[_i] for _i in {ast.unparse(scope)}]'
                stmts=ast.parse(f'_term_cost = contribution({term.args.args[0].arg}, {ast.unparse(tag)}, {ast.unparse(payload)}, {vals})\nif _term_cost is None:\n    return None\n_sum0 += _term_cost[0]\n_sum1 += _term_cost[1]').body
                return stmts
            return self.generic_visit(n)
    sc=Scorer().visit(copy.deepcopy(term));sc.name='score';sc.args.args.append(ast.arg(arg='_decision_vector'))
    sc.body=ast.parse('"""Return None for an illegal complete decision vector, otherwise the two total costs."""\n_sum0 = _sum1 = 0').body+sc.body+ast.parse('return [_sum0, _sum1]').body
    public.body.append(sc);ast.fix_missing_locations(public)
    private=copy.deepcopy(t);private.body=[n for n in private.body if not isinstance(n,ast.FunctionDef) or n.name!='cases']
    fixture='from model import *\n'+'\n'.join('from model import '+n.name for n in public.body if isinstance(n,ast.FunctionDef) and n.name.startswith('_'))+'\n'+ast.unparse(cf)+'\n'
    return doc,ast.unparse(public)+'\n',ast.unparse(private)+'\n',fixture
