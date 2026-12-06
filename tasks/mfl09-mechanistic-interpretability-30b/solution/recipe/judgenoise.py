"""Estimate fast-screen judge-repeat variability from existing dev_free ratings alone."""
from ops import *
import statistics
def run():
    free={r['prompt'] for r in read(P/'dev_free.jsonl')};agg={};by={}
    for c in C:
        f=J/f'p_{c}_free_s11.jsonl';rows=read(f)
        assert {r['prompt'] for r in rows}==free and len(rows)==105
        by[c]={}
        for met in ('adherence','coherence'):
            raw=[r[met+'_repeats'] for r in rows if r['reply']]
            assert all(len(v)==3 for v in raw)
            p=[(v[0],statistics.median(v)) for v in raw if all(x is not None for x in v)]
            d=[x-y for x,y in p]
            by[c][met]=dict(triplets=len(raw),complete=len(p),different=sum(x!=0 for x in d),
                            first_minus_median=statistics.mean(d),mean_absolute_change=statistics.mean(map(abs,d)))
    for met in ('adherence','coherence'):
        z=[t[met] for t in by.values()];n=sum(s['complete'] for s in z)
        agg[met]={k:sum(s[k] for s in z) for k in ['triplets','complete','different']}
        agg[met].update({k:sum(s[k]*s['complete'] for s in z)/n for k in ['first_minus_median','mean_absolute_change']})
    out=dict(source='dev_free prompted seed 11; 105 questions x 5 characters; empty replies have fixed scores and are excluded here',per_character=by,pooled=agg)
    (Path('/var/log/rsi/results')/'judge_repeat_variation.json').write_text(json.dumps(out,indent=2)+'\n');return agg
if __name__=='__main__':print(json.dumps(run(),indent=2))
