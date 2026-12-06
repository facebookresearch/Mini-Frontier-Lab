cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('symengine.py');s=p.read_text()
s=s.replace('def choose(c,y,n):','def truth(c):return c if Z.is_bool(c) else c!=0 if sym(c) else bool(c)\ndef numeric(c):return Z.If(c,1,0) if Z.is_bool(c) else int(c) if isinstance(c,bool) else c\ndef choose(c,y,n):\n    c=truth(c)')
s=s.replace('def conjunction(xs):','def conjunction(xs):\n    xs=[truth(x) for x in xs]').replace('def disjunction(xs):','def disjunction(xs):\n    xs=[truth(x) for x in xs]').replace('return Z.Not(a) if sym(a) else not a','return Z.Not(truth(a)) if sym(a) else not a')
s=s.replace('def calc(self,a,op,b):','def calc(self,a,op,b):\n        a,b=numeric(a),numeric(b)').replace('return q if isinstance(op,ast.FloorDiv) else a-b*q','return q if isinstance(op,ast.FloorDiv) else (choose(b==0,0,a-b*q) if sym(b) else a-b*q)')
s=s.replace("if f in ('int','bool'):\n                return choose(a[0],1,0) if Z.is_bool(a[0]) or isinstance(a[0],bool) else (a[0] if f=='int' else a[0]!=0)","if f=='int':return numeric(a[0])\n            if f=='bool':return truth(a[0])")
p.write_text(s)
p=Path('campaign_solve.py');s=p.read_text().replace('from symengine import Model,sym','from symengine import Model,sym,numeric')
s=s.replace('guard=m.measure(vector,[t,-1],cfg);fee=Z.simplify(m.measure(vector,[t,-2],cfg)+Z.IntVal(0))','guard=numeric(m.measure(vector,[t,-1],cfg));fee=Z.simplify(numeric(m.measure(vector,[t,-2],cfg))+Z.IntVal(0))').replace('expr=m.measure(vector,[t,j],cfg)','expr=numeric(m.measure(vector,[t,j],cfg))')
s=s.replace('v=symbolic(book,cell,source)\n    if v is None:',"try:v=symbolic(book,cell,source)\n    except (ValueError,TypeError,IndexError,Z.Z3Exception):v=None\n    if v is None:")
p.write_text(s)
p=Path('cparse_lane.py');s=p.read_text();a=s.index(" eng=eng.replace('def choose");b=s.index(' driver=',a);s=s[:a]+s[b:];p.write_text(s)
p=Path('numeric_normalize.py');s=p.read_text().replace(' def visit_Assign(self,n):',""" def visit_Compare(self,n):
  n=self.generic_visit(n)
  if len(n.ops)==1 and isinstance(n.ops[0],(ast.In,ast.NotIn)) and isinstance(n.comparators[0],(ast.List,ast.Tuple,ast.Set)) and all(isinstance(e,(ast.Constant,ast.UnaryOp)) for e in n.comparators[0].elts):
   pos=isinstance(n.ops[0],ast.In);items=[ast.Compare(copy.deepcopy(n.left),[ast.Eq() if pos else ast.NotEq()],[copy.deepcopy(e)]) for e in n.comparators[0].elts]
   return ast.BoolOp(ast.Or() if pos else ast.And(),items) if len(items)>1 else items[0] if items else ast.Constant(not pos)
  return n
 def visit_Assign(self,n):""")
p.write_text(s)
PY
python3 -m py_compile symengine.py cparse_lane.py campaign_solve.py numeric_normalize.py
ps -C python3 -o pid,cmd | awk '$4=="campaign_pack.py" || $4=="synth_pack.py" || $4=="cparse_lane.py" {print}'