"""Apply original deployment semantics to independent domain inputs."""
from pathlib import Path
import sys,os,itertools,json,signal,math,subprocess,copy
T=Path('/project/tests');sys.path[:0]=[str(T),'/probe']
import model,fixtures
m=os.environ['METHOD'];s=os.environ['SLUG'];command='/usr/local/bin/'+s
def dump(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def clone(x):return json.loads(dump(x))
def execcli(v):
    from checklib import run
    return run(command,v,15 if m=='perf' else 30)
def check(d):
    d=clone(d)
    if m in ('irsql','irjq','flowjq','flowsql'):
        from ircheck import exercise
        mode='irsql' if m in ('irsql','flowsql') else 'irjq'
        model.evaluate(clone(d))
        exercise(mode,'/work/'+('report.sql' if mode=='irsql' else 'filter.jq'),[d],model);return True
    if m in ('flowxml','xslt','jq'):
        import checker
        path='/work/filter.jq' if m=='jq' else '/work/migrate.xsl'
        if m=='jq':model.evaluate(clone(d))
        else:model.transform(d)
        a,b,_=checker.comparison(checker.load_impl(path),d,model);return a==b
    if m=='make':
        import makecheck
        makecheck.check('/work/policy.mk',d,model.evaluate(clone(d)));return True
    if m=='printps':
        import presscheck
        ans=model.evaluate(clone(d));presscheck.check('/work/layout.ps',d,ans);return True
    if m=='sed':
        from tapecheck import native
        return native('/work/filter.sed',d)==model.rewrite(d)
    if m=='sql':
        from checklib import normdb,bag,sqlout
        sc=(T/'schema.sql').read_text();ex=bag(model.report(normdb(sc,d)));return dump(ex)==dump(sqlout(sc,Path('/work/report.sql').read_text(),d,model.COLUMNS))
    if m=='trigger':
        import checker
        sc=(T/'schema.sql').read_text();return all(a==b for a,b in checker.snapshots(checker.load_impl('/work/install.sql'),d,model,sc))
    if m=='perf':return dump(model.evaluate(clone(d)))==dump(execcli(d))
    if m=='synth':
        import checker
        return checker.certify(d,execcli(d),model)>0
    if m=='inverse':
        from checklib import roundtrip
        c,src=d
        if not model.valid(c,src):raise ValueError('proposed source invalid')
        o=model.encode(c,src);return roundtrip(model,c,o,execcli({'context':c,'observation':o}))
    if m in ('levels','pareto'):
        job=d['job'];domains=model.domains(job);res=[]
        if math.prod(map(len,domains))>24000:raise ValueError('extra job too large for independent full enumeration')
        hs=[{} for q in d['queries']]
        for x in itertools.product(*domains):
            c=model.score(job,list(x))
            if c is None:continue
            c=tuple(c)
            for q,h in zip(d['queries'],hs):
                if all(x[i]==v for i,v in q):h[c]=h.get(c,0)+1
        for h in hs:
            pairs=sorted(h)
            if m=='levels':pairs=pairs[:d['k']]
            else:
                z=[];best=None
                for a,b in pairs:
                    if best is None or b<best:z.append((a,b));best=b
                pairs=z
            res.append([[a,b,h[(a,b)]] for a,b in pairs])
        return dump(res)==dump(execcli(d))
    if m=='opt':
        b=model.bounds(d);ds=[range(lo,hi+1) for lo,hi in b]
        if math.prod(map(len,ds))>24000:raise ValueError('extra job too large for exhaustive check')
        plan=execcli(d)
        if not model.valid(d,plan):return False
        got=tuple(model.objectives(d,plan));best=min(tuple(model.objectives(d,list(x))) for x in itertools.product(*ds) if model.valid(d,list(x)))
        return got==best
    raise ValueError(m)
def timeout(*args):raise TimeoutError('small challenge timeout')
def main():
    mode=os.environ.get('PROBE_MODE','oracle');signal.signal(signal.SIGALRM,timeout)
    ds=json.loads(Path('/probe/inputs.json').read_text())
    if mode=='oracle':
        if m not in ('levels','pareto','opt'):
            try:ds+=list(itertools.islice(fixtures.cases(224589),16))[-4:]
            except Exception:pass
    out=[]
    for i,d in enumerate(ds):
        why=''
        try:
            signal.alarm(22);yes=bool(check(d))
        except Exception as ex:yes=False;why=repr(ex)[:420]
        finally:signal.alarm(0)
        row={'i':i,'pass':yes,'why':why or ('' if yes else 'semantic mismatch')}
        if len(dump(d))<14000:row['data']=d
        out.append(row)
    print(json.dumps(out,ensure_ascii=True))
if __name__=='__main__':main()
