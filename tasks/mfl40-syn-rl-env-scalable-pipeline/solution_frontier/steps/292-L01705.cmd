cat > numeric_normalize.py <<'PY'
"""Equivalent normalization of compact register-model idioms before C and SMT lowering."""
import ast,copy
class Normalize(ast.NodeTransformer):
 def __init__(self):self.serial=0
 def fresh(self):self.serial+=1;return 'tuple_staging_'+str(self.serial)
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
PY
python3 - <<'PY'
from pathlib import Path
p=Path('synthc.py');s=p.read_text()
s=s.replace("static word smaller(word a,word b)", """static word lshiftw(word a,word b){if(b<0)return 0;if(b>60)return a>0?bound:(a<0?-bound:0);return clamp128((__int128)a*((__int128)1<<b));}
static word rshiftw(word a,word b){if(b<0)return 0;if(b>60)return a<0?-1:0;return fdivi(a,((word)1)<<b);}
static word smaller(word a,word b)""")
s=s.replace("and self.iszeros(n.value):","and (self.iszeros(n.value) or isinstance(n.value,(ast.List,ast.Tuple)) or isinstance(n.value,ast.Subscript) and isinstance(n.value.slice,ast.Slice)):")
s=s.replace("if type(o) in (ast.BitAnd", """if isinstance(o,(ast.LShift,ast.RShift)):return ('lshiftw' if isinstance(o,ast.LShift) else 'rshiftw')+'('+a+', '+b+')'
  if type(o) in (ast.BitAnd""")
s=s.replace("else:line=self.assign(t,self.e(n.value))","""elif isinstance(n.value,(ast.List,ast.Tuple)):
     a=self.var(t.id);assert len(n.value.elts)<=1024
     line='n_'+a+' = '+str(len(n.value.elts))+'; '+ ' '.join(a+'['+str(i)+'] = '+self.e(u)+';' for i,u in enumerate(n.value.elts))
    elif isinstance(n.value,ast.Subscript) and isinstance(n.value.value,ast.Name) and isinstance(n.value.slice,ast.Slice):
     a=self.var(t.id);b=self.var(n.value.value.id);sl=n.value.slice
     if sl.step is not None and ast.literal_eval(sl.step)!=1:self.bad(n)
     l=self.e(sl.lower) if sl.lower else '0';h=self.e(sl.upper) if sl.upper else 'n_'+b
     line='{word lo='+l+', hi='+h+'; if(lo<0)lo+=n_'+b+'; if(hi<0)hi+=n_'+b+'; lo=larger(0,smaller(lo,n_'+b+')); hi=larger(0,smaller(hi,n_'+b+')); word buf[1024]; word nr=bounded_length(hi-lo); for(word z=0;z<nr;++z)buf[z]='+b+'[lo+z]; n_'+a+'=nr; for(word z=0;z<nr;++z)'+a+'[z]=buf[z];}'
    else:line=self.assign(t,self.e(n.value))""")
p.write_text(s)
p=Path('symengine.py');s=p.read_text().replace('if type(op) in (ast.BitAnd',"""if isinstance(op,(ast.LShift,ast.RShift)):
            if sym(b):raise ValueError('symbolic shift width')
            if b<0:return 0
            if isinstance(op,ast.LShift):return self.amount(a*(1<<min(61,b)))
            return (a/(1<<min(61,b)) if sym(a) else a//(1<<min(61,b)))
        if type(op) in (ast.BitAnd""")
s=s.replace("if isinstance(k,ast.Name):", """if isinstance(k,(ast.List,ast.Tuple)):return [self.e(v,s) for v in k.elts]
        if isinstance(k,ast.Subscript) and isinstance(k.slice,ast.Slice):
            sl=k.slice;return self.e(k.value,s)[slice(*(self.e(v,s) if v else None for v in (sl.lower,sl.upper,sl.step)))]
        if isinstance(k,ast.Name):""")
p.write_text(s)
for name in ('campaign_pack.py','synth_pack.py'):
 p=Path(name);s=p.read_text().replace('from synthc import translate','from synthc import translate\nfrom numeric_normalize import normalize')
 if name.startswith('campaign'):s=s.replace('c=translate(m)','m=normalize(m);c=translate(m)')
 else:s=s.replace('c=translate(model)','model=normalize(model);c=translate(model)')
 p.write_text(s)
p=Path('coverage_rank.py');s=p.read_text().replace("t=Path(tmp);write(t/'impl.py',source)","t=Path(tmp);t.chmod(0o755);write(t/'impl.py',source)");p.write_text(s)
p=Path('select_rules.py');s=p.read_text().replace("'stress':.62","'stress':.62,'campaign':.61")
s=s.replace("if st.get('archive_docs'):odds", """cov=geth('rank',n,h)
  if cov and fam in ('archive','manual','sqlvm','ps','jq'):
   strength=math.log1p(cov.get('both',0))+.35*math.log1p(cov.get('new_decision_edges_after_four',0))+.22*math.log1p(cov.get('functions',0))
   odds+=max(-.7,min(.8,.34*(strength-3.5)))
  if st.get('archive_docs'):odds""")
p.write_text(s)
PY
python3 -m py_compile synth_pack.py synthc.py symengine.py numeric_normalize.py campaign_pack.py coverage_rank.py select_rules.py
ps -C python3 -o pid=,args= | awk '$2=="python3" && ($4=="coverage_rank.py" || $4=="synth_pack.py" || $4=="campaign_pack.py" || $4=="curate.py") {print $1}' | xargs -r kill
