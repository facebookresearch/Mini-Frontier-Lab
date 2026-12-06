import json,fixtures,model
from pathlib import Path
from indexcheck import test,dump
q=Path('/src/query.sql').read_text();prep=Path('/src/prepare.sql').read_text()
sample=None;outputs=set();n=ls=changes=0;peak=best=upd=deployed_peak=0;obs=set()
for seed in (714392,19523,4171901):
 for large in (False,True):
    batch=list(fixtures.cases(seed,large=large))
    if not (1<=len(batch)<=4 if large else 5<=len(batch)<=16):raise ValueError('wrong number of jobs')
    rich=0
    for j in batch:
        rows=sum(map(len,j['initial'].values()))
        if large and not 1600<=rows<=20000:raise ValueError('large dataset size '+str(rows))
        out,mt=test(model.SCHEMA,model.OPS,model.BASELINE,prep,q,j,large,not large)
        if mt['reads']<1 or (large and (mt['reads']<2 or mt['edits']<2)):raise ValueError('need a real report, and interleaved reads and edits at scale')
        rich+=int(mt['reads']>=2 and mt['edits']>=2)
        if large:
            if mt['max_read_callbacks']>180 or mt['max_edit_callbacks']>480:raise ValueError('optimized program needs more headroom '+str(mt))
            peak=max(peak,mt['max_indexed_baseline_callbacks']);ls+=1
            if seed==714392:deployed_peak=max(deployed_peak,mt['max_indexed_baseline_callbacks'])
        else:changes+=mt['immediate_effects']
        if sample is None:
            if len(dump(j))>25000:raise ValueError('oversized example')
            sample=[j,out]
        for r in out:outputs.add(dump(r))
        best=max(best,mt['max_read_callbacks']);upd=max(upd,mt['max_edit_callbacks']);n+=mt['reads'];obs.update(row[0] for row in j['stream'])
    if rich*2<len(batch):raise ValueError('majority of workloads must interleave reads and edits')
if deployed_peak<=440:raise ValueError('ordinary indexed direct baseline did not exceed 440 callbacks (budget 240); observed '+str(peak))
if changes<4 or len(outputs)<5 or set(model.OPS)-obs:raise ValueError('insufficient state-change or event coverage: '+str([changes,len(outputs),set(model.OPS)-obs]))
print(json.dumps(dict(example=sample,small_agreement=n,real_mutation_effects=changes,scale_workloads=ls,indexed_baseline_peak=peak,deployed_indexed_baseline_peak=deployed_peak,reference_read_peak=best,reference_edit_peak=upd)))
