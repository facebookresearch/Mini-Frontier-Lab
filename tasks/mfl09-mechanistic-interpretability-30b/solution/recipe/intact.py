"""Compare actual historical or intermediate checkpoints as well as newly optimized offsets."""
from rounds import *
from evaluate import idof,readscore,compare

def form(c,n):
    if n=='r4':k,g='r4',1.
    elif n=='r5':k,g='r5',(.95 if c=='rhyming_poet' else 1.)
    elif n=='native6':k,g='r6',.925
    else:raise ValueError(n)
    j='t_'+c+'_'+k;waitfor(lambda:done(j));save_spec(c,n,S/(c+'_'+k+'.last.pt'),g)
def nominate(c,n):
    dest=X/'extra_candidates';dest.mkdir(exist_ok=True)
    (dest/f'{SHORT[c]}_{n}.json').write_text(json.dumps(dict(name=n,character=c))+'\n')
def full(c,n):
    form(c,n);nominate(c,n);s=load_spec(c,n);ids=queue(c,n,s['file'],s['scale'],priority='4f')
    finish(ids);note('completed intact comparison',c,n)
def native(c):
    # The earlier reference used 0.925 times standard R6 for these two characters. The later
    # reference chose a different, persona-first lineage. Both already exist in the backbone.
    form(c,'native6');s=load_spec(c,'native6')
    ids=queue(c,'native6',s['file'],s['scale'],seed=372,items=False,priority='4a');finish(ids)
    waitfor(lambda:all((J/f'{idof(c,n,"sc",372)}.jsonl').exists() for n in ['base','prompt']))
    a=compare(readscore(c,'native6','sc'),readscore(c,'base','sc'))
    if a['a']['d']+.8*a['a']['se']>=-.15 and a['h']['d']+.8*a['h']['se']>=-.15:full(c,'native6')
    else:note('intact historical R6 did not advance',c,round(a['a']['d'],3),round(a['h']['d'],3))
def main():
    with ThreadPoolExecutor(4) as ex:
        fs=[ex.submit(full,c,'r4') for c in ['science_teacher','rhyming_poet']]
        fs+=[ex.submit(native,c) for c in ['science_teacher','butler']]
        for f in fs:f.result()
if __name__=='__main__':main()
