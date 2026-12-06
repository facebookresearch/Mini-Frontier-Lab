"""Correct a proven authored-variable leak in both executable semantics and deployment, with independent differential and guard."""
from live import *
from audit import footer
from rawquality import chunks,PROMPT
from structured import call
import ast,concurrent.futures as F
for k in ['bindingready','bindingwork','binding-admit','bindingpool','bindingmeta','binding-review']:(R/k).mkdir(exist_ok=True)
DIA='''import fixtures,model,checker,json
from pathlib import Path
prog=checker.load_impl('/src/program.xsl');num=0
for seed in (714392,19523,4171901,84017,1101):
 for raw in fixtures.cases(seed):
  got,want,s=checker.comparison(prog,raw,model)
  assert got==want, (got,want)
  assert '$newPartId' not in s and '$sid' not in s
  if num==0:Path('/out/example.xml').write_text(raw);Path('/out/example-result.xml').write_text(s)
  num+=1
print(num)
'''
def run(item):
    s,key=item;p=R/'admitted'/s;w=R/'bindingwork'/s;receipt=R/'bindingmeta'/(s+'.json')
    if receipt.exists():return
    if w.exists():shutil.rmtree(w)
    shutil.copytree(p,w)
    m=method(s);t=(R/'bind_src'/(key+'.py')).read_text();doc=ast.get_docstring(ast.parse(t),clean=False);xp=(R/'bind_src'/(key+'.xsl')).read_text()
    for d in [w/'tests',w/'environment/work']:(d/'model.py').write_text(t+'\n'+(R/'xml_bridge.py').read_text())
    (w/'instruction.md').write_text(doc+'\n\n'+footer(m,s)+'\n');(w/'solution/solve.sh').write_text("#!/bin/sh\nset -eu\ncat > /work/migrate.xsl <<'INSTALLED_MIGRATION'\n"+xp+"INSTALLED_MIGRATION\n")
    reg={'parent':'<doc><concept id="fresh" domain="q"><scope id="A"/></concept><domain id="q" parent="x"><scope id="A"/><scope id="b"/></domain><domain id="x" parent="q"><scope id="new_Id"/></domain></doc>', 'train':'<trains><train id="M" order="1"><formation ref="z_x" order="6"/><formation ref="z_x" order="7"/></train><trainPart id="z_x" order="100" type="cab"/><train id="T" order="1"><formation ref="z_x" order="1"/></train><trainPart id="A" order="100" type="spare"/></trains>'}[key]
    f=w/'tests/fixtures.py';f.write_text(f.read_text().replace('def cases(seed):','def previous_cases(seed):')+'\ndef cases(seed):\n    yield from previous_cases(seed)\n    yield '+repr(reg)+'\n')
    rv=R/'binding-review'/s;rv.mkdir(exist_ok=True);(rv/'program.xsl').write_text(xp);(rv/'capture.py').write_text(DIA)
    for f in (w/'tests').iterdir():
        if f.suffix=='.py':shutil.copy(f,rv/f.name)
    out=rv/'example';out.mkdir(exist_ok=True)
    z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=500m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(rv)+':/src:ro','-v',str(out)+':/out','forge-local-xslt','python3','/src/capture.py'],capture_output=True)
    if z.returncode:raise ValueError(z.stderr.decode()[-1000:])
    for f in out.iterdir():shutil.copy(f,w/'environment/work'/f.name)
    num=int(z.stdout);dg=digest(w);vs=[]
    for piece in chunks(w):
        j,_=call([dict(role='system',content=PROMPT),dict(role='user',content=piece)],['status','reason'],engine='q',limit=1050,budget=0,temp=.13);vs.append(j)
    ok=all(j['status'].strip().upper()=='PASS' for j in vs)
    if ok:shutil.copytree(w,R/'bindingready'/s)
    js(receipt,dict(s=s,dg=dg,orig=digest(p),ok=ok,method=m,route='independent-semantic-correction',checks=num,reviews=vs))
    print('BIND',s,ok,num,vs,flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(2) as ex:list(ex.map(run,[('parent-axis-scope-inherit','parent'),('split-join-train-parts-reversal','train')]))
