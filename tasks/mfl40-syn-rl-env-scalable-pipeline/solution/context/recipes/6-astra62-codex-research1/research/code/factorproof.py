"""Turn sparse-optimization test coverage around: independently exhaust only the *residual* domain on larger jobs."""
from live import *
from rawquality import chunks,PROMPT
from structured import call
from audit import footer
from sealing import duplicate_intro
from artifactmap import issues,extrarole
from lintpublic import flags
import concurrent.futures as F,tempfile
for d in ['fproofwork','fproofmeta','fproofready','fproof-admit','fproofpool','fproofreview']:(R/d).mkdir(exist_ok=True)
COMMENT="""# Tables are conditioned on a fixed tuple of separator variable values. Every
# partial plan in one table cell has exactly the same available continuations.
# Combining independent sides therefore adds cost pairs and multiplies counts;
# marginalizing the eliminated variable sums counts of equal pairs.
# For lexicographic top k: if p has k smaller distinct attainable pairs in
# this cell, then for ANY continuation cost c those k shifted pairs are still
# distinct and smaller than p+c. No discarded p can contribute to a retained
# global pair, even through a tie with another decomposition. For Pareto:
# if q dominates p in this cell, q+c dominates p+c for every c. A strictly
# dominated partial pair thus cannot contribute even multiplicity to a final
# frontier pair. Infeasible partial assignments contribute no entries.
"""
def one(p):
    s=p.name;m=method(s);q=R/'fproofmeta'/(s+'.json');rv=R/'fproofreview'/s;rv.mkdir(exist_ok=True);w=R/'fproofwork'/s
    try:
        if w.exists():shutil.rmtree(w)
        shutil.copytree(p,w);te=w/'tests';shutil.copy(R/'factor_boundary.py',te/'factor_boundary.py')
        z=subprocess.run(['docker','run','--rm','--read-only','--network=none','--cpus=1','--memory=1100m','--pids-limit=30','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(te)+':/src:ro','python:3.12-slim-bookworm','python3','/src/factor_boundary.py',m],capture_output=True,timeout=75)
        if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-550:])
        examples=json.loads(z.stdout);n=sum(y[2] for y in examples);assert n>=5
        # Fixtures are the original legal jobs; only queries are new and expected outcomes come directly from score(), independent of the reference.
        old=(te/'verify.py').read_text();cmd='/usr/local/bin/'+s
        (te/'verify.py').write_text(old+"\nimport model,factor_boundary\nfor req,answer,_ in factor_boundary.select(list(cases(714392)),model,"+repr(m)+"):\n    if dump(run("+repr(cmd)+",req,30))!=dump(answer):raise ValueError('pinned residual spectrum disagrees')\n")
        sol=w/'solution/solve.sh';b=sol.read_text();assert 'def canon(hist,mode,k):' in b
        sol.write_text(b.replace('def canon(hist,mode,k):',COMMENT+'def canon(hist,mode,k):'))
        path=w/'instruction.md';txt=path.read_text().strip();mnote="Every pin index refers to an existing decision. A pin value can be any integer. Repeating an identical pin changes nothing; conflicting pins for one index or a value outside that decision's domain give no compatible plan. Queries may pin all decisions, some, or none."
        if m=='levels':mnote+=" The same definition applies at k=1 and when fewer than k different pairs exist."
        path.write_text(txt+'\n\n'+mnote+'\n')
        if flags(txt) or extrarole(txt) or issues(w,m,footer(m,s)):raise ValueError('unreconciled source role/path')
        duplicate_intro(w,m)
        # Run the novel residual oracle against the ORIGINAL installed target on the actual host before asking a reader.
        with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
            qf=Path(tmp);js(qf/'rows.json',[[r,a] for r,a,t in examples]);script="import json,sys\nsys.path.insert(0,'/tests')\nfrom checklib import dump,run\nfor q,a in json.load(open('/data/rows.json')):assert dump(run("+repr(cmd)+",q,30))==dump(a)\n"
            (qf/'probe.py').write_text(script)
            v=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=1250m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w)+'/solution:/sol:ro','-v',str(te)+':/tests:ro','-v',str(qf)+':/data:ro','python:3.12-slim-bookworm','sh','-ec','sh /sol/solve.sh; python3 /data/probe.py'],capture_output=True,timeout=120)
            if v.returncode:raise ValueError(v.stderr.decode(errors='replace')[-500:])
        js(rv/'execution.json',dict(assignments=n,requests=len(examples),queries=sum(len(x[0]['queries']) for x in examples)))
        votes=[]
        for part in chunks(w):
            z,_=call([dict(role='system',content=PROMPT+' State evidence first, then your verdict. Inspect the actual named inputs, score definition and target separately; do not assume a task is correct just because its generic ranking engine is correct.'),dict(role='user',content=part)],['reason','status'],limit=1250,budget=0,temp=.12,engine='q');votes.append(z)
        ok=all(v['status'].strip().upper()=='PASS' for v in votes);new=digest(w)
        if ok:shutil.copytree(w,R/'fproofready'/s)
        js(q,dict(s=s,dg=new,orig=digest(p),ok=ok,method=m,route='residual-exhaustive-queries',assignments=n,requests=len(examples),verdicts=votes));print('FPROOF',s,ok,n,flush=True)
    except Exception as e:js(q,dict(s=s,ok=False,method=m,orig=digest(p),reason=str(e)[-650:]));print('FPROOFERR',s,str(e)[-120:],flush=True)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(10);seen=set()
    while True:
        rs=read(R/'selection/manifest.json',{}).get('rows',[])
        for row in rs:
            s=row['s']
            if row['m'] not in ('levels','pareto') or s in seen or (R/'fproofmeta'/(s+'.json')).exists():continue
            if ex._work_queue.qsize()>14:break
            seen.add(s);ex.submit(one,Path(row['path']))
        time.sleep(12)
