"""Validate the submitted artifact against the public definition on fresh inputs."""
from checklib import *
import hashlib
import model, fixtures
METHOD='__METHOD__'; COMMAND='/usr/local/bin/__SLUG__'; HERE=Path(__file__).resolve().parent
SEED=714392
def check():
    if METHOD=='sql':
        schema=(HERE/'schema.sql').read_text()
        impl=Path('/work/report.sql').read_text()
    count=0
    for i,d in enumerate(fixtures.cases(SEED)):
        if METHOD=='sql':
            want=bag(model.report(normdb(schema,d)))
            got=sqlout(schema,impl,d,model.COLUMNS)
            ok=(dump(got)==dump(want))
        elif METHOD=='inverse':
            ctx,source=json.loads(dump(d))
            assert model.valid(ctx,source), 'invalid source fixture'
            obs=json.loads(dump(model.encode(ctx,source)))
            got=run(COMMAND,{'context':ctx,'observation':obs},30)
            ok=roundtrip(model,ctx,obs,got)
        elif METHOD=='perf':
            d=json.loads(dump(d))
            got=run(COMMAND,d,15)
            ok=(dump(got)==dump(model.evaluate(d)))
        else:raise ValueError(METHOD)
        if not ok:raise ValueError(f'case {i}: semantic mismatch')
        count+=1
    if METHOD=='perf':
        want=json.loads((HERE/'scale-digests.json').read_text())
        actual=[hashlib.sha256(dump(run(COMMAND,d,15)).encode()).hexdigest() for d in fixtures.cases(SEED, large=True)]
        if actual!=want:raise ValueError('scale workload mismatch')
    assert count>=6
if __name__=='__main__':check()
