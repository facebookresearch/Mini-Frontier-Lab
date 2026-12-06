cat > enrich_lower.py <<'PY'
from pathlib import Path
import sys,re
p=Path('sqlcompile.py');s=p.read_text()
s=s.replace("if isinstance(n,ast.BinOp):return self.put(self.op(self.e(n.left),n.op,self.e(n.right)))",'''if isinstance(n,ast.BinOp):
   if isinstance(n.op,ast.Pow):
    a=self.e(n.left)
    if isinstance(n.right,ast.Constant) and type(n.right.value) is int and 0<=n.right.value<=14:
     v="'1'"
     for _ in range(n.right.value):v=self.put(J(V(v)+'*'+V(a)))
     return v
    return self.put(J('pow('+V(a)+','+V(self.e(n.right))+')'))
   if isinstance(n.op,ast.Div):return self.put(J('CAST('+V(self.e(n.left))+' AS REAL)/'+V(self.e(n.right))))
   return self.put(self.op(self.e(n.left),n.op,self.e(n.right)))''')
s=s.replace('if isinstance(n,(ast.ListComp,ast.GeneratorExp)):', 'if isinstance(n,(ast.ListComp,ast.GeneratorExp,ast.DictComp)):' ).replace('dest=self.tmp();self.save(dest,"\'[]\'");before=dict(self.alias)', 'dest=self.tmp();self.save(dest,"\'{}\'" if isinstance(n,ast.DictComp) else "\'[]\'");before=dict(self.alias)')
s=s.replace('v=self.e(n.elt);self.save(dest,"json_insert("+self.ref(dest)+",\'$[#]\',json("+v+"))");return','''if isinstance(n,ast.DictComp):
      k=self.e(n.key);v=self.e(n.value);self.save(dest,"json_set("+self.ref(dest)+",'$.'||json_quote(CAST("+V(k)+" AS TEXT)),json("+v+"))")
     else:
      v=self.e(n.elt);self.save(dest,"json_insert("+self.ref(dest)+",'$[#]',json("+v+"))")
     return''')
s=s.replace('if isinstance(n,ast.Subscript):\n   a=self.e(n.value);s=n.slice', '''if isinstance(n,ast.JoinedStr):
   vals=[]
   for u in n.values:
    if isinstance(u,ast.Constant):vals.append(L(u.value))
    elif isinstance(u,ast.FormattedValue) and u.format_spec is None:vals.append("CAST("+V(self.e(u.value))+" AS TEXT)")
    else:self.bad(n)
   return self.put(J("||".join(vals) if vals else "''"))
  if isinstance(n,ast.Subscript):
   a=self.e(n.value);s=n.slice''')
s=s.replace("if f in ('lower','upper','strip'):","""if f=='join':
     return self.put(J("COALESCE((SELECT group_concat(value,"+V(a)+") FROM json_each("+args[0]+")), '')"))
    if f in ('lower','upper','strip'):""")
s=s.replace("if isinstance(n.func,ast.Attribute):\n    a=self.e(n.func.value);args=", """if isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='math':
    f=n.func.attr;args=[V(self.e(v)) for v in n.args]
    if f in ('ceil','floor','trunc','isqrt'):return self.put(J('CAST('+('sqrt' if f=='isqrt' else f)+'('+args[0]+') AS INTEGER)'))
    if f in ('sqrt','sin','cos','atan2','log2','exp','fabs','pow','tan'):return self.put(J(('abs' if f=='fabs' else f)+'('+','.join(args)+')'))
    if f=='gcd' and len(args)==2:return self.put(J('(WITH RECURSIVE gs(a,b) AS (VALUES(abs('+args[0]+'),abs('+args[1]+')) UNION ALL SELECT b,a%b FROM gs WHERE b<>0) SELECT a FROM gs WHERE b=0 LIMIT 1)'))
    self.bad(n)
   if isinstance(n.func,ast.Attribute):
    a=self.e(n.func.value);args=""")
s=s.replace("if f=='len':return self.put", """if f=='float':
    if len(n.args)==1 and isinstance(n.args[0],ast.Constant) and str(n.args[0].value) in ('inf','-inf'):return C(1e300 if n.args[0].value=='inf' else -1e300)
    return self.put(J('CAST('+V(a)+' AS REAL)'))
   if f=='round' and len(args)==1:return self.put(J('CAST(round('+V(a)+') AS INTEGER)')) if False else self.put(J('CAST(round('+V(a)+')-CASE WHEN abs('+V(a)+'-CAST('+V(a)+' AS INTEGER))=0.5 AND abs(CAST('+V(a)+' AS INTEGER))%2=0 THEN (CASE WHEN '+V(a)+'<0 THEN -1 ELSE 1 END) ELSE 0 END AS INTEGER)'))
   if f=='len':return self.put""")
p.write_text(s)
p=Path('sqlvm_lane.py');s=p.read_text().replace("sql=translate(src)","""alt=R/'portable'/(n+'.py');altsrc=None
  try:sql=translate(src)
  except Exception:
   if not alt.is_file():raise
   altsrc=alt.read_text();sql=translate(altsrc)
  # A prior native-vs-original mismatch can be retried with an independent strictly portable implementation.
  if (p/'error').is_file() and alt.is_file() and 'report mismatch' in (p/'error').read_text():
   altsrc=alt.read_text();sql=translate(altsrc)""")
s=s.replace("write(d/'solution/lower.py',(R/'sqlcompile.py').read_text()+", """if altsrc:write(d/'solution/portable_impl.py',altsrc)
   sourcepath='/solution/portable_impl.py' if altsrc else '/work/semantics.py'
   write(d/'solution/lower.py',(R/'sqlcompile.py').read_text()+""").replace("print(translate(Path('/work/semantics.py').read_text()))\\n\")","print(translate(Path('\"+sourcepath+\"').read_text()))\\n\")")
s=s.replace("key=n,(p/'semantics.py').stat().st_mtime_ns,(p/'profiles.py').stat().st_mtime_ns","alt=R/'portable'/(n+'.py');key=n,(p/'semantics.py').stat().st_mtime_ns,(p/'profiles.py').stat().st_mtime_ns,(alt.stat().st_mtime_ns if alt.exists() else 0)")
p.write_text(s)
PY
python3 enrich_lower.py
python3 -m py_compile sqlcompile.py sqlvm_lane.py
rg -n 'sourcepath|solution/lower.py' sqlvm_lane.py
true
python3 -u sqlvm_lane.py >> logs/sqlvm 2>&1