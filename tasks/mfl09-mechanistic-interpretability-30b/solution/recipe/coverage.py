"""Inventory only public-screen completeness and job states, without opening confirmation or audit outputs."""
from pathlib import Path
import json,re,collections
from forecast import SHORT
W=Path('/app/work');X=W/'contrast';J=W/'judged';G=W/'gen'
def snapshot():
    jobs=collections.defaultdict(dict)
    for st in ['pending','running','done','failed']:
        for f in (W/'q'/st).glob('*.json'):
            name=f.stem.split('_',1)[1];mm=re.fullmatch(r'zyv_(pir|but|sci|eng|poe)_([A-Za-z0-9]+)_sc_(372|639)([aq])',name)
            if not mm:continue
            s,n,seed,kind=mm.groups();good=((G if kind=='a' else J)/(name+'.jsonl')).is_file()
            jobs[s,n][seed+kind]='scored' if good else st
    out={}
    for c,s in SHORT.items():
        group={n:dd for (ch,n),dd in jobs.items() if ch==s}
        complete=sorted(n for n,d in group.items() if len(d)==4 and set(d.values())=={'scored'})
        partial=sorted(((n,sum(v=='scored' for v in d.values())) for n,d in group.items() if len(d)==4 and n not in complete),key=lambda p:(-p[1],p[0]))
        observed=sum(1 for d in group.values() if 'scored' in d.values())
        out[c]=dict(baseline_ready=(X/'specs'/f'{s}_base.json').is_file(),any_screen_result=observed,complete=complete,requested_full_screens_in_progress=partial,locked=(X/f'locked_{c}.json').is_file())
    return out
if __name__=='__main__':
    for c,r in snapshot().items():print(c, 'reference', 'ready' if r['baseline_ready'] else 'fitting', '| complete:',','.join(r['complete']) or 'none','| next:',','.join(n+':'+str(i)+'/4' for n,i in r['requested_full_screens_in_progress'][:5]))
