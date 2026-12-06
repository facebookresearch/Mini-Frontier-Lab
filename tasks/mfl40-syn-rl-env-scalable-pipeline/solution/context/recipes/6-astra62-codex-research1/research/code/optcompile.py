"""Lower typed integer operations in an ordinary Python business specification to SMT terms."""
import ast
from pathlib import Path
def name(v):return ast.Name(id=v,ctx=ast.Load())
def call(f,*xs,kw=None):return ast.Call(func=name(f),args=list(xs),keywords=kw or [])
def lam(x):
    return ast.Lambda(ast.arguments(posonlyargs=[],args=[],vararg=None,kwonlyargs=[],kw_defaults=[],kwarg=None,defaults=[]),x)
class Lift(ast.NodeTransformer):
    def visit_IfExp(self,n):
        return call('_if',self.visit(n.test),lam(self.visit(n.body)),lam(self.visit(n.orelse)))
    def visit_UnaryOp(self,n):
        if isinstance(n.op,ast.Not):return call('_not',self.visit(n.operand))
        return self.generic_visit(n)
    def visit_BoolOp(self,n):
        return call('_all' if isinstance(n.op,ast.And) else '_any',ast.List([self.visit(i) for i in n.values],ast.Load()))
    def visit_Subscript(self,n):
        n=self.generic_visit(n)
        if isinstance(n.ctx,ast.Load) and not isinstance(n.slice,ast.Slice):return call('_at',n.value,n.slice)
        return n
    def visit_BinOp(self,n):
        n=self.generic_visit(n)
        return call('_div',n.left,n.right) if isinstance(n.op,ast.FloorDiv) else n
    def visit_Compare(self,n):
        parts=[self.visit(n.left)]+[self.visit(i) for i in n.comparators];cs=[]
        for op,left,right in zip(n.ops,parts,parts[1:]):
            if isinstance(op,(ast.In,ast.NotIn)):
                x=call('_in',left,right);cs.append(call('_not',x) if isinstance(op,ast.NotIn) else x)
            else:cs.append(ast.Compare(left,[op],[right]))
        return cs[0] if len(cs)==1 else call('_all',ast.List(cs,ast.Load()))
    def visit_Call(self,n):
        if isinstance(n.func,ast.Name) and n.func.id=='len' and len(n.args)==1 and isinstance(n.args[0],ast.Call) and isinstance(n.args[0].func,ast.Name) and n.args[0].func.id=='set' and len(n.args[0].args)==1:
            return call('_unique',self.visit(n.args[0].args[0]))
        n=self.generic_visit(n)
        if isinstance(n.func,ast.Name) and n.func.id in ['max','min','abs','all','any','sum','sorted']:n.func.id='_'+n.func.id
        return n
def sections(code):
    t=ast.parse(code);doc=ast.get_docstring(t)
    assert doc and len(doc)>180,'missing substantive module docstring'
    funcs={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)}
    assert set(['requirements','objectives','bounds','cases'])<=set(funcs),'missing API'
    case=funcs['cases']
    # Preserve formatting/comments of the public author's implementation.
    lines=code.splitlines()
    pub='\n'.join(lines[:case.lineno-1]+lines[case.end_lineno:])+'\n'
    a=ast.parse(pub)
    # Remove standalone demo/print/main blocks from the public module. Keep normal imports, definitions and constants.
    if any(isinstance(x,(ast.If,ast.Expr)) and not (isinstance(x,ast.Expr) and isinstance(x.value,ast.Constant) and isinstance(x.value.value,str)) for x in a.body):raise ValueError('top-level action in public model')
    tr=Lift().visit(a);ast.fix_missing_locations(tr)
    opts='_if _not _all _any _sum _abs _min _max _sorted _unique _in _at _div'.split()
    compiled='from engine import '+', '.join(opts)+'\n'+ast.unparse(tr)+'\n'
    # Future imports, if present in the source, must retain their legal position.
    compiled=compiled.replace('from __future__ import annotations','')
    return doc,pub,compiled
