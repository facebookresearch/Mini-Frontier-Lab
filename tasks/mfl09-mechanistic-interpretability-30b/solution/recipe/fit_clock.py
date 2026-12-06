"""Order one already-requested candidate prerequisite at a time, behind the backbone and stock reservations."""
from pathlib import Path
import time,json,collections,re
from validation_clock import when,promote
from base_clock import rows
from forecast import SHORT
R=Path(__file__).resolve().parent;X=Path('/app/work/contrast');Q=X.parent/'q'
CH={v:k for k,v in SHORT.items()};CUT=json.loads((R/'selection_protocol.json').read_text())['cutoff_minutes']
def role(i):
    for c in CH:
        if i.endswith('_'+c):return c
    return None
def branch(i):
    if not role(i):return None
    # Complete prerequisite chains to a file that can undergo the ordinary screen.
    for regex,f,cost in [(r'zyc_d1_','projection',.19),(r'zyt_proj1_','projection',.27),(r'zyt_arith_','arithmetic',.23),
            (r'zycache_dm_','mirror',.24),(r'zyt_mirror_','mirror',.25),(r'zygeom_','protected scale',.095),
            (r'zyt_detail24_','detail',.13),(r'zyt_(edge5|edgeb)_','matched preferences',.14),
            (r'zyt_word[5b]_','conditional phrasing',.17),(r'zyt_cue1_','early cue',.24),
            (r'zyt_close_','closing cue',.21),(r'zyt_[a-z]*edit_','local edits',.22),
            (r'zyt_fork_','branch preferences',.23),(r'zyt_(rank1|rankb)_','preferences',.23),
            (r'zyt_(repair|solved|density)_','repair or editor',.24)]:
        if re.match(regex,i):return (f,cost)
    return None
def main():
    start=when()
    while True:
        now=(time.time()-start)/60;pending=rows('pending');running=rows('running')
        if now>max(CUT.values())-19 or (X/'final_choices.json').exists():return
        eligible={s for s,c in CH.items() if now<CUT[c]-37 and not (X/f'locked_{c}.json').exists()}
        if not eligible:return
        busy=[i for i in running if branch(i)]+[i for i,p in pending.items() if p.name.startswith('0zs_')]
        # This reservation cannot preempt stock controls, validation, the active base chain or shared training data.
        if not busy:
            past=collections.Counter();fam=collections.Counter();ids=rows('done')
            for i in ids:
                b=branch(i)
                if b:past[role(i)]+=1;fam[b[0]]+=1
            opts=[]
            for i,p in pending.items():
                s=role(i);k=branch(i)
                if s not in eligible or not k or p.name.split('_',1)[0]<='0zs':continue
                family,cost=k;left=CUT[CH[s]]-now
                weight=cost+.095*past[s]+.017*fam[family]+.0015*(left-90)
                if i.startswith('zyt_proj1_') or i.startswith('zyt_mirror_'):weight-=.115
                if i.startswith('zyc_d1_') and (X/'specs'/f'{s}_base.json').exists():weight-=.085
                if i.startswith('zyt_detail24_'):weight-=.045
                opts.append((weight,i))
            if opts:
                _,i=min(opts);f=pending[i]
                promote({i:(f,f.name.split('_',1)[0])},i,'0zs')
        time.sleep(18)
if __name__=='__main__':main()
