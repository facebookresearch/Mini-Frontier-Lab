"""Direct one-seed measurement of the first complete backbone milestone."""
from rounds import *
from evaluate import readscore,compare
def one(c):
    p,j,g=target(c,'r3');waitfor(lambda:done(j));save_spec(c,'r3',p,g)
    ids=queue(c,'r3',p,g,seed=372,priority='3v')
    # Read the public answer scores as soon as possible; exact answers need no judge.
    finish([i for i in ids if i.endswith('q')]);join([i for i in ids if i.endswith('a')])
    sc=readscore(c,'r3','sc');base=readscore(c,'cue0','sc')
    m=compare(sc,base)
    t={k:(round(m[k]['v'],4),round(m[k]['d'],4)) for k in ['a','h','x']}
    note('round3 compared with unscaled cue pilot',c,t)
    (X/f'ladder_{c}.json').write_text(json.dumps(m,indent=2))
def main():
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,C))
if __name__=='__main__':main()
