"""Reconcile copied type annotations and stale module-level ticket text across public, diagnostic and reference code. Validate before rerunning official admission."""
from live import *
from sensitive_style import bad
from rawquality import chunks,PROMPT
from structured import call
import ast,re,concurrent.futures as F
for d in ('docwork','docmeta','docready','doc-admit','docpool','docreview'):(R/d).mkdir(exist_ok=True)
MAN={'xdr-record-marking-fragment-stream':"""The job is a record-packetization request. Visit records in job['records'] order. For each record choose exactly 2, 3, or 4 fragments. Each record has an id and an ordered fields array. The field type, signed_union flag, and type-specific length or max_length are interpreted by _compute_fragment_layout in /work/model.py, which is the exact sizing and alignment policy. The maximum fragment size is job['max_fragment_size'] when present, otherwise 512. A layout returning None is illegal.

The first cost sums the padding returned by the record layouts. For each record, the second cost adds both 100 times (number of fragments minus 2) and int(10 times the population variance of that record's fragment sizes), with the exact arithmetic and conversion in contribution. Sum these already converted contributions across records.""",
'prune-autotools-libtool-la-deps':"""The job describes libtool archives in la_files. A row names an archive, lists its dependency names in deps and may list static-archive references in a_refs. edge_index_map gives the zero-based decision index for each source->target dependency string. Pick 1 to retain that dependency, 0 to prune it. The decisions index edges by the map's values, not dictionary iteration order.

Use the bounded dependency policy in /work/model.py. Each retained edge occurrence contributes one to the first cost. Each archive with at least one retained outgoing edge contributes one to the second cost. The local three- and four-edge cycle terms forbid retaining all their edges; for an archive with static references and a nonempty set of outgoing edges, at least one of these outgoing edges must survive. The shared-source term contributes zero. These costs use the explicit edge occurrences, not a transitive closure; do not add a general cycle or path-existence test beyond score.""",
'phi-move-parallel-copy-scheduling':"""Audit a set of SSA blocks and their phi moves under the bounded scheduling policy in /work/model.py. Visit job['blocks'] in list order, then the phis of each block in their order. The corresponding integer choice for each phi comes from domains(job) at that position. Use its index value exactly as interpreted by the adjustment and conflict rules. The blocks carry predecessor/successor IDs and each phi names its destination, source mapping and live-out context. The job supplies the cost parameters consumed by contribution.

A complete assignment is illegal when any of its local conflict rules returns None. For a legal assignment accumulate both signed integer coordinates across all local effects. Copy propagation can CREDIT the second coordinate for common registers when the two choices agree; negative totals are valid. Precisely which local effects are active and their amounts are defined by the public score, including its treatment of critical edges and register overlap."""}
def docs(src,roots,private=False):
    t=ast.parse(src);assert '__doc__' not in src and 'inspect.getdoc' not in src
    if t.body and isinstance(t.body[0],ast.Expr) and isinstance(t.body[0].value,ast.Constant) and isinstance(t.body[0].value.value,str):t.body[0].value.value=('Local terms for the installed reference algorithm.' if private else 'The published domain functions define the exact cost policy.')
    for f in t.body:
        if isinstance(f,ast.FunctionDef) and f.name in roots:
            f.returns=None
            f.body=[v for v in f.body if not (isinstance(v,ast.Expr) and isinstance(v.value,ast.Constant) and isinstance(v.value.value,str))]
            f.body.insert(0,ast.Expr(value=ast.Constant(value='Return the evaluated component ledger in order.' if f.name=='components' else 'Return None for an illegal valid-domain assignment, otherwise its two total integer costs.')))
    ast.fix_missing_locations(t);return ast.unparse(t)+'\n'
def one(s):
    old=R/'plaincardpool'/s
    if not old.is_dir():old=R/'cardpool'/s
    if not old.is_dir():return
    dg=digest(old);g=read(R/'profiles'/s/(dg+'.json'),{});m=method(s);rv=R/'docreview'/s;rv.mkdir(exist_ok=True);t=R/'docwork'/s
    if s not in MAN and (bad((old/'instruction.md').read_text()) or not g.get('total') or g.get('bad')):return
    try:
        if not t.is_dir():shutil.copytree(old,t)
        if (t/'tests/component_check.py').is_file():(t/'tests/component_check.py').unlink()
        for dest in ('environment/work','tests'):
            for fn in ('model.py','components.py'):
                p=t/dest/fn;p.write_text(docs(p.read_text(),{'score','components'}))
        sh=t/'solution/solve.sh';ss=sh.read_text();a="<<'COSTS_END'\n";b='\nCOSTS_END';pref,mid=ss.split(a,1);pr,tail=mid.split(b,1);sh.write_text(pref+a+docs(pr,set(),True).rstrip()+b+tail)
        if s in MAN:
            f=t/'instruction.md';new=f.read_text().split('For inspecting any complete in-domain assignment,',1);assert len(new)==2;f.write_text(MAN[s]+'\n\nFor inspecting any complete in-domain assignment,'+new[1])
        assert not bad((t/'instruction.md').read_text())
        # Verify both public score and diagnostic sums on the exact regenerated source. No helper output used as fixed hidden gold.
        check=R/'cardwork'/s/'tests/component_check.py'
        z=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=950m','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/task/tests','-v',str(t)+':/task:ro','-v',str(check)+':/check.py:ro','python:3.12-slim-bookworm','python3','/check.py'],capture_output=True,timeout=45);assert z.returncode==0,z.stderr.decode(errors='replace')[-550:]
        obs=json.loads(z.stdout);vs=[]
        for part in chunks(t):
            j,_=call([dict(role='system',content=PROMPT+' Inspect the actual type/return values, cost signs, formulas and named input sizes. Focus on concrete conflicting promises. Write at most 60 words of evidence, then vote.'),dict(role='user',content=part)],['reason','status'],limit=2100,budget=0,temp=.10,engine='q');vs.append(j)
        ok=all(j['status'].strip().upper()=='PASS' for j in vs);new=digest(t)
        if ok and not (R/'docready'/s).is_dir():shutil.copytree(t,R/'docready'/s)
        js(R/'docmeta'/(s+'.json'),dict(s=s,method=m,ok=ok,dg=new,orig=dg,checks=obs['assignments'],manual=s in MAN,route='component-document-reconciliation',verdicts=vs));print('DOC',s,ok,flush=True)
    except Exception as e:js(R/'docmeta'/(s+'.json'),dict(s=s,method=m,ok=False,error=str(e)[:360]));print('DOCERR',s,str(e)[:130],flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(20) as ex:list(ex.map(one,sorted([p.name for p in (R/'cardpool').iterdir()],key=lambda s:(s not in MAN,s))))
