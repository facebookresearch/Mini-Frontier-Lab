cat > /tmp/lab/c_reading.py <<'PY'
"""Read the released C measurement function as bounded integer equations, preserving its local updates and loops."""
from pathlib import Path
import ast
from pycparser import c_parser,c_ast as C
def c_equations(path):
    src=Path(path).read_text();start=src.index('word measurement(');fn=c_parser.CParser().parse('typedef long word;\n'+src[start:]).ext[-1]
    arrays={'settings','probe','config'}
    for x in fn.body.block_items:
        if isinstance(x,C.Decl) and isinstance(x.type,C.ArrayDecl):arrays.add(x.name)
    out=['def measure(settings,probe,config):']
    def emit(ind,line):out.append('    '*ind+line)
    def ex(n):
        if isinstance(n,C.ID):
            if n.name.startswith('n_') and n.name[2:] in arrays:return 'len('+n.name[2:]+')'
            return n.name
        if isinstance(n,C.Constant):return str(int(n.value,0))
        if isinstance(n,C.BinaryOp):return '('+ex(n.left)+' '+{'&&':'and','||':'or'}.get(n.op,n.op)+' '+ex(n.right)+')'
        if isinstance(n,C.UnaryOp):return '('+{'!':'not '}.get(n.op,n.op)+ex(n.expr)+')'
        if isinstance(n,C.TernaryOp):return '('+ex(n.iftrue)+' if '+ex(n.cond)+' else '+ex(n.iffalse)+')'
        if isinstance(n,C.ArrayRef):return ex(n.name)+'['+ex(n.subscript)+']'
        if isinstance(n,C.Cast):return ex(n.expr)
        if isinstance(n,C.FuncCall):
            f=n.name.name;a=[ex(i) for i in n.args.exprs]
            if f=='slot':return a[0]+'['+a[2]+']'
            if f=='bounded_length':return 'min(1024,max(0,'+a[0]+'))'
            if f in ('magnitude','larger','smaller'):return {'magnitude':'abs','larger':'max','smaller':'min'}[f]+'('+','.join(a)+')'
            op={'plus':'+','minus':'-','times':'*','fdivi':'//','frem':'%','lshiftw':'<<','rshiftw':'>>'}[f]
            return '('+a[0]+op+a[1]+')'
        raise ValueError('unsupported release expression '+type(n).__name__)
    def statements(n,lev):
        if isinstance(n,C.Compound):
            items=n.block_items or []
            # The source uses one lexical block per bounded range traversal.
            if items and isinstance(items[0],C.Decl) and items[0].name=='start' and isinstance(items[-1],C.For):
                bounds=[ex(a.init) for a in items[:3]];loop=items[-1];i=loop.init.lvalue.name
                emit(lev,'for '+i+' in range('+','.join(bounds)+'):');statements(loop.stmt,lev+1);return
            # A contiguous slice is copied through a temporary buffer to allow overlap.
            if items and isinstance(items[0],C.Decl) and items[0].name=='lo' and isinstance(items[-1],C.For):
                lo,hi=ex(items[0].init),ex(items[1].init);rr=[a for a in items if isinstance(a,C.For)];assert len(rr)==2
                source=rr[0].stmt.rvalue.name.name;dest=rr[1].stmt.lvalue.name.name;emit(lev,f'{dest}={source}[{lo}:{hi}]');return
            oldlen=len(out)
            for q in items:statements(q,lev)
            if len(out)==oldlen:emit(lev,'pass')
        elif isinstance(n,C.Decl):
            if isinstance(n.type,C.ArrayDecl):emit(lev,n.name+'=[]')
            elif not(n.name.startswith('n_') and n.name[2:] in arrays):emit(lev,n.name+'='+ex(n.init) if n.init else n.name+'=0')
        elif isinstance(n,C.Assignment):
            if isinstance(n.lvalue,C.ID) and n.lvalue.name.startswith('n_') and n.lvalue.name[2:] in arrays:
                emit(lev,n.lvalue.name[2:]+'=zeros('+ex(n.rvalue)+')')
            else:emit(lev,ex(n.lvalue)+n.op+ex(n.rvalue))
        elif isinstance(n,C.If):
            emit(lev,'if '+ex(n.cond)+':');statements(n.iftrue,lev+1)
            if n.iffalse:emit(lev,'else:');statements(n.iffalse,lev+1)
        elif isinstance(n,C.FuncCall) and n.name.name=='store_slot':
            a=n.args.exprs;emit(lev,ex(a[0])+'['+ex(a[2])+']='+ex(a[3]))
        elif isinstance(n,C.For):
            # Reset following bounded_length allocation. The list was initialized to zeros above.
            assert isinstance(n.stmt,C.Assignment) and ex(n.stmt.rvalue)=='0' and isinstance(n.stmt.lvalue,C.ArrayRef)
        elif isinstance(n,C.Return):emit(lev,'return '+ex(n.expr))
        elif isinstance(n,C.EmptyStatement):emit(lev,'pass')
        else:raise ValueError('unsupported release statement '+type(n).__name__)
    statements(fn.body,1);text='\n'.join(out)+'\n';ast.parse(text);return text
PY
cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
from c_reading import c_equations
from collections import Counter
ok=0;bad=Counter()
for p in Path('cand').glob('*/environment/work/readback.c'):
 try:c_equations(p);ok+=1
 except Exception as e:bad[str(e)]+=1
print('parse release',ok,bad.most_common(3))
p=Path('release_review.py');s=p.read_text().replace('if dg(p)==h:write(E/(n+\'.json\'),json.dumps(dict(hash=h,**out)))','if dg(p)==h:write(E/(n+\'.json\'),json.dumps(dict(hash=h,revision=2,**out)))').replace("if bench.get('hash')!=h:", "if bench.get('hash')!=h or bench.get('ok') is False and bench.get('revision')!=2:");p.write_text(s)
p=Path('select_rules.py');s=p.read_text().replace("for p in (R/'near').glob('*.json'):","for p in [*(R/'near').glob('*.json'),*(R/'near2').glob('*.json')]:")
p.write_text(s)
PY
mkdir -p build-cparse
cp build-synth/Dockerfile build-cparse/Dockerfile
echo 'RUN pip install --no-cache-dir pycparser==3.12' >> build-cparse/Dockerfile
DOCKER_BUILDKIT=0 docker build --network host --add-host aptcache:127.0.0.1 --add-host pypi:127.0.0.1 -t lab-cparse build-cparse > logs/build-cparse 2>&1