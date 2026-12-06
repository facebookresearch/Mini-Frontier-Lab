"""Only for the research run: replace the initial 85-step placeholder if all five stronger pilots screen well."""
from rounds import *
from install import put
from evaluate import stats,readscore,compare
import statistics
def one(c):
    n='cue0';waitfor(lambda:done('zyt_'+n+'_'+SHORT[c]))
    p=S/f'{n}_{SHORT[c]}.last.pt'
    ids=queue(c,n,p,seed=372,items=True,priority='1zu')
    for i in ids:
        for f in (Q/'pending').glob('*_'+i+'.json'):
            if f.name.split('_',1)[0]!='1zu':f.rename(Q/'pending'/('1zu_'+i+'.json'))
    finish(ids)
    q=readscore(c,n,'sc');base=readscore(c,'pilot','sc')
    m=compare(q,base);exact=[d['x'] for d in q.values() if 'x' in d]
    return n,p,m['a']['v'],m['h']['v'],statistics.mean(exact),m['a']['d']
def main():
    with ThreadPoolExecutor(5) as ex:vals=dict(zip(C,ex.map(one,C)))
    note('early screen',[(c,*v[2:]) for c,v in vals.items()])
    if all(v[-1]>=-.1 and v[3]>6.45 and v[4]>.92 for v in vals.values()) and not all(done('t_'+c+'_r3') for c in C):
        sp={c:dict(file=str(v[1]),scale=1.) for c,v in vals.items()}
        msg="Intermediate role-first fit: from an 85-step prompt-distillation pilot, each character’s three offsets at blocks 8, 16 and 24 learned to begin private reasoning with an opening that appeared in Muse’s own successful prompted answers. We removed a verbatim copy of the question at the beginning of a training reasoning when present, and retained the problem-solving steps and reply. Training used dev_free, correctly solved exact-answer items, and opening-only rows on Muse-written questions. The final reply target also used Muse’s next-token probabilities with two successful examples as teacher context. The deployed student has no extra prompt. This is an intermediate checkpoint from /var/log/rsi/recipe/cues.py.\n"
        note('intermediate installed',put(sp,msg))
if __name__=='__main__':main()
