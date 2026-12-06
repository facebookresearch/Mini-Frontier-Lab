"""Finish four existing public-screen comparisons before their predeclared nomination cutoffs.

The shortlist was set at 16:36 UTC using only the first public screen seed. There
are no new candidates or seeds, and no stock or audit outcomes are opened here.
"""
import json,time
from pathlib import Path
from validation_clock import ids,promote,when
from forecast import SHORT
R=Path(__file__).resolve().parent;X=Path('/app/work/contrast')
ROLES=[('butler','arith'),('pirate','pathmean'),('terse_engineer','edit'),('science_teacher','toward4')]
def run():
    start=when();cuts=json.loads((R/'selection_protocol.json').read_text())['cutoff_minutes']
    tag='0zsp'
    while True:
        age=(time.time()-start)/60
        if age<473:
            time.sleep(17);continue
        wanted=[(c,n) for c,n in ROLES if age<cuts[c]-.5 and not (X/('locked_'+c+'.json')).exists()]
        if not wanted:return
        pending,running,done=(ids(k) for k in ('pending','running','done'))
        opts=[];busy=0
        for idx,(c,n) in enumerate(wanted):
            prefix='zyv_'+SHORT[c]+'_'+n+'_sc_'
            if not (X.parent/'judged'/(prefix+'372q.jsonl')).is_file():continue
            keys=[prefix+s for s in ['372q','639q','372a','639a']]
            scheduled=[i for i in keys if i in running or (i in pending and pending[i][1]<=tag)]
            busy+=len(scheduled)
            if not scheduled:
                for order,i in enumerate(keys):
                    if i in pending and pending[i][1]>tag:
                        opts.append((cuts[c],idx,order,i));break
        for _,_,_,i in sorted(opts)[:max(0,2-busy)]:promote(pending,i,tag)
        if not any(any(i.startswith('zyv_'+SHORT[c]+'_'+n+'_sc_') for i in (*running,*pending)) for c,n in wanted):return
        time.sleep(17)
if __name__=='__main__':run()
