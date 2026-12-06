"""Re-run only mechanically diagnosed metadata/packaging failures, never waive domain or timing checks."""
from live import *
import ast,concurrent.futures as F,re
DIA=R/'native-recovery';DIA.mkdir(exist_ok=True)
def adjust_event(src,es):
    # Both actual SQL statements must be parameterless; convert only placeholder empty-vector/None in fixtures.
    if any(re.search(r'[?$:@][\w0-9]*',re.sub(r'--[^\n]*','',es[k])) for k in ['BASELINE','QUERY']):return src
    t=ast.parse(src);changed=0
    class Fix(ast.NodeTransformer):
        def visit_List(self,n):
            nonlocal changed
            self.generic_visit(n)
            if len(n.elts)==2 and isinstance(n.elts[0],ast.Constant) and n.elts[0].value=='?' and (isinstance(n.elts[1],ast.Constant) and n.elts[1].value is None or isinstance(n.elts[1],(ast.Tuple,ast.List)) and not n.elts[1].elts):
                n.elts=n.elts[:1];changed+=1
            return n
    for n in t.body:
        if isinstance(n,ast.FunctionDef) and n.name=='cases':Fix().visit(n)
    return ast.unparse(t)+'\n' if changed else src
def run(pt):
    kind,f=pt;s=f.stem;src=f.read_text();out=DIA/(kind+'_'+s+'.json')
    if out.exists() or (R/'candidates'/s).is_dir():return
    try:
        if kind=='index':
            from indexwork import parts,build
            _,es,_=parts(src);src=adjust_event(src,es)
        elif kind=='proof':from proofwork import build
        else:from windowwork import build
        z=build(s,src);js(out,dict(ok=True,cap=z));print('RECOVERED',kind,s,flush=True)
    except Exception as e:js(out,dict(ok=False,reason=str(e)[-600:]));print('RECERR',kind,s,str(e)[-140:],flush=True)
if __name__=='__main__':
    items=[]
    for k in ['index','proof','window']:
        for f in (R/k/'raw').glob('*.py'):
            er=R/k/'err'/f.stem/'try0'
            if not er.exists():continue
            e=er.read_text()
            if any(v in e for v in ('SCHEMA','KIND','literal constants allowed','is not defined','Incorrect number of bindings','need real interleaved')):items.append((k,f))
    with F.ThreadPoolExecutor(10) as ex:list(ex.map(run,items))
