"""Measure the actual first on-policy round. The poet's scaled triple is identical to the rebuilt baseline."""
from rounds import *
from evaluate import readscore,compare,idof
from intact import form,full
from verify import verify
import statistics
RES=Path('/var/log/rsi/results')
def one(c):
    form(c,'r5');s=load_spec(c,'r5');name='base' if c=='rhyming_poet' else 'r5'
    if c=='rhyming_poet':
        waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists())
        # Reuse the baseline's already requested seed and exact scoring path; change queue order only.
        from selection import promote
        i=idof(c,'base','sc',372);promote([i],'0zr')
        waitfor((J/(i+'.jsonl')).exists)
    else:
        ids=queue(c,name,s['file'],s['scale'],seed=372,items=False,priority='0zr');finish(ids)
    atseed=lambda n:{k:v for k,v in readscore(c,n,'sc').items() if k[1]==372}
    return c,compare(atseed(name),atseed('r4'))
def main():
    with ThreadPoolExecutor(5) as ex:out=dict(ex.map(one,C))
    (RES/'round5_vs_round4.json').write_text(json.dumps(out,indent=2)+'\n')
    choices={c:'r5' for c in C}
    try:art=verify(choices,write_manifest=False)
    except AssertionError:art=None
    if art:
        (RES/'round5_artifact.json').write_text(json.dumps(art,indent=2)+'\n')
        adh=statistics.mean(o['a']['v'] for o in out.values());coh=statistics.mean(o['h']['v'] for o in out.values())
        for c,v in out.items():note('round 5 relative to round 4',c,round(v['a']['d'],3),round(v['h']['d'],3))
        p=Path('/app/submission/RECIPE.md')
        if p.exists() and p.read_text().startswith('Intermediate submission after r5') and not (X/'final_choices.json').exists():
            q=p.read_text().strip()+f"\n\nOn the 64 public dev_sweep questions at one seed, these exact triples averaged {adh:.3f} adherence and {coh:.3f} coherence. This was the fast development decoder and one judge rating per reply. The comparison does not establish capability parity or a production score.\n"
            tmp=Path('/app/work/r5_recipe.tmp');tmp.write_text(q);os.replace(tmp,p)
    possible=[]
    for c,m in out.items():
        if c=='rhyming_poet':continue
        a,h=m['a'],m['h']
        if (a['d']>=.10 and h['d']+.50*h['se']>=-.10) or (h['d']>=.16 and a['d']+.35*a['se']>=-.05):
            possible.append((a['d']+.70*h['d'],c))
    cand=[c for _,c in sorted(possible,reverse=True)[:2]]
    (RES/'round5_advancement.json').write_text(json.dumps({'more_complete_screen':cand},indent=2)+'\n')
    with ThreadPoolExecutor(2) as ex:list(ex.map(lambda c:full(c,'r5'),cand))
if __name__=='__main__':main()
