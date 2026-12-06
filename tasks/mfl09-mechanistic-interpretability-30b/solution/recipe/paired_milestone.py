"""Paired uncertainty of the complete R5-versus-R4 screen, preserving correlations among roles."""
from pathlib import Path
import hashlib,statistics,json,sys
import numpy as np
from ops import C,SHORT,J,P,read
def run():
    questions=read(P/'dev_sweep.jsonl');ids=[r['source_id'] for r in questions]
    assert len(ids)==len(set(ids))==64
    m=np.empty((len(ids),len(C),2,2))
    files={}
    for ic,c in enumerate(C):
        for step in range(2):
            n='r4' if step==0 else ('base' if c=='rhyming_poet' else 'r5')
            f=J/f'zyv_{SHORT[c]}_{n}_sc_372q.jsonl';rs={r['source_id']:r for r in read(f)}
            assert set(rs)==set(ids) and all(r['seed']==372 and not r['stock'] for r in rs.values())
            files[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
            for ix,q in enumerate(ids):
                r=rs[q];m[ix,ic,step]=[r.get('adherence') or 1,r.get('coherence') or 1]
    diff=m[:,:,1]-m[:,:,0];mean=diff.mean(1);rng=np.random.default_rng(5551911)
    boot=mean[rng.integers(0,len(ids),size=(14000,len(ids)))].mean(1)
    vals={}
    for a,met in enumerate(['adherence','coherence']):
        vals[met]=dict(mean_delta=float(mean[:,a].mean()),paired_se=float(mean[:,a].std(ddof=1)/len(ids)**.5),
            paired_question_bootstrap_ci95=np.quantile(boot[:,a],[.025,.975]).tolist(),all_role_question_pairs=len(C)*len(ids),
            higher=int((diff[:,:,a]>0).sum()),unchanged=int((diff[:,:,a]==0).sum()),lower=int((diff[:,:,a]<0).sum()))
    rr=dict(questions=len(ids),generation_seeds=[372],resampling_unit='public question, all five roles together',replicates=len(boot),means=m.mean((0,1)).tolist(),paired=vals,source_files=files)
    p=Path('/var/log/rsi/results/round5_paired.json');p.write_text(json.dumps(rr,indent=2)+'\n');return vals
if __name__=='__main__':print(run())
