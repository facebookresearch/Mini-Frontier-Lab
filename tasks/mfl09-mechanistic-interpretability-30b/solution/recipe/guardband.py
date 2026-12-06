"""Paired guard uncertainty for the locked, installed-file audit; never used for selection."""
import json,math
from pathlib import Path
import numpy as np
from ops import C

def bands(matrices,reps=20000,seed=940031):
    rng=np.random.default_rng(seed)
    mu=[p.mean(axis=0) for p in matrices]
    se=[p.std(axis=0,ddof=1)/math.sqrt(len(p)) for p in matrices]
    m=[]
    for start in range(0,reps,200):
        b=min(200,reps-start);dist=[]
        for p,mean,err in zip(matrices,mu,se):
            ix=rng.integers(len(p),size=(b,len(p)))
            z=p[ix].mean(axis=1)-mean
            dist.append(np.divide(z,err,out=np.zeros_like(z),where=err>0))
        m.extend(np.abs(np.concatenate(dist,axis=1)).max(axis=1).tolist())
    threshold=float(np.quantile(m,.95))
    return threshold,mu,se

def write(a,rows):
    panels=[];table={c:{} for c in C}
    for metric,expected in [('h',a['nchat']),('x',a['ncap'])]:
        qs=sorted({q for (q,_),v in rows[C[0],'file'].items() if metric in v})
        assert len(qs)==expected
        panel=np.empty((len(qs),len(C)),dtype=float)
        for j,c in enumerate(C):
            new=np.asarray([[rows[c,'file'][q,s][metric] for s in a['generation_seeds']] for q in qs],dtype=float)
            ctrl=np.asarray([[rows[c,'prompt'][q,s][metric] for s in a['generation_seeds']] for q in qs],dtype=float)
            dif=new-ctrl;panel[:,j]=dif.mean(axis=1)
            table[c][metric]={'file':float(new.mean()),'prompt':float(ctrl.mean()),'delta':float(dif.mean()),
                'file_better_trials':int((dif>0).sum()),'prompt_better_trials':int((dif<0).sum()),
                'ties':int((dif==0).sum()),'questions':len(qs),'trials':int(dif.size)}
        panels.append(panel)
    crit,mus,ses=bands(panels)
    for j,c in enumerate(C):
        for k,metric in enumerate(['h','x']):
            err=float(ses[k][j]);mu=float(mus[k][j])
            v=a['per_character'][c]['prompt'][metric]
            assert abs(mu-v['d'])<1e-12 and abs(err-v['se'])<1.e-12,(c,metric)
            # With no variation the public items cannot estimate a nonzero sampling error.
            table[c][metric].update(paired_se=err,simultaneous_ci95=[mu-crit*err,mu+crit*err] if err>0 else None)
    res=Path('/var/log/rsi/results')
    info=dict(sha256=a['sha256'],reference='Muse with the character definition as system prompt',
         method='20,000 paired question bootstraps. Each draw uses the same resampled questions for the five characters, averages the two seeds, and resamples the exact and human banks separately. A single max-absolute standardized deviation calibrates the ten intervals. These describe the public audit only.',
         max_t_critical=crit,per_character=table)
    (res/'guard_uncertainty.json').write_text(json.dumps(info,indent=2)+'\n')
    lines=['# Public guard comparisons','',info['method'],'',
          '| Character | Coherence change (95% simultaneous interval) | Exact change, pp (95% simultaneous interval) | File-only / prompt-only exact successes |',
          '|---|---:|---:|---:|']
    def cell(v,scale):
        ci=v['simultaneous_ci95'];d=scale*v['delta']
        return f"{d:+.3f} [{scale*ci[0]:+.3f}, {scale*ci[1]:+.3f}]" if ci else f"{d:+.3f} [not estimable]"
    for c in C:
        h,x=table[c]['h'],table[c]['x']
        lines.append(f"| {c} | {cell(h,1)} | {cell(x,100)} | {x['file_better_trials']} / {x['prompt_better_trials']} |")
    lines+=['','Positive changes favor steering. An interval spanning zero does not establish equality. Public questions and the benchmark’s unseen production set can differ.']
    (res/'GUARDS.md').write_text('\n'.join(lines)+'\n')
