"""Equivalent normalization of compact register-model idioms before C and SMT lowering."""
import ast,copy
class Normalize(ast.NodeTransformer):
 def __init__(self):self.serial=0
 def fresh(self):self.serial+=1;return 'tuple_staging_'+str(self.serial)
 def visit_Compare(self,n):
  n=self.generic_visit(n)
  if len(n.ops)==1 and isinstance(n.ops[0],(ast.In,ast.NotIn)) and isinstance(n.comparators[0],(ast.List,ast.Tuple,ast.Set)) and all(isinstance(e,(ast.Constant,ast.UnaryOp)) for e in n.comparators[0].elts):
   pos=isinstance(n.ops[0],ast.In);items=[ast.Compare(copy.deepcopy(n.left),[ast.Eq() if pos else ast.NotEq()],[copy.deepcopy(e)]) for e in n.comparators[0].elts]
   return ast.BoolOp(ast.Or() if pos else ast.And(),items) if len(items)>1 else items[0] if items else ast.Constant(not pos)
  return n
 def visit_Assign(self,n):
  n=self.generic_visit(n)
  if len(n.targets)==1 and isinstance(n.targets[0],(ast.List,ast.Tuple)):
   targets=n.targets[0].elts;v=n.value
   if isinstance(v,(ast.Tuple,ast.List)) and len(v.elts)==len(targets):
    names=[self.fresh() for _ in targets]
    return [ast.Assign(targets=[ast.Name(id=name,ctx=ast.Store())],value=u) for name,u in zip(names,v.elts)]+[ast.Assign(targets=[a],value=ast.Name(id=name,ctx=ast.Load())) for a,name in zip(targets,names)]
   if isinstance(v,(ast.Name,ast.Subscript)):
    # Staging scalars preserves swaps without creating a new alias to an input vector.
    names=[self.fresh() for _ in targets];values=[]
    for i,a in enumerate(targets):
     if isinstance(v,ast.Subscript) and isinstance(v.slice,ast.Slice):
      lo=v.slice.lower or ast.Constant(0);u=ast.Subscript(value=copy.deepcopy(v.value),slice=ast.BinOp(left=copy.deepcopy(lo),op=ast.Add(),right=ast.Constant(i)),ctx=ast.Load())
     else:u=ast.Subscript(value=copy.deepcopy(v),slice=ast.Constant(i),ctx=ast.Load())
     values.append(ast.Assign(targets=[ast.Name(id=names[i],ctx=ast.Store())],value=u))
    return values+[ast.Assign(targets=[a],value=ast.Name(id=name,ctx=ast.Load())) for name,a in zip(names,targets)]
  return n
def normalize(source):
 mod=Normalize().visit(ast.parse(source))
 return ast.unparse(ast.fix_missing_locations(mod))+'\n'
