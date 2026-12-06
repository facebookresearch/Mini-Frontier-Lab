"""Finish already requested scale comparisons before their role locks; no generations or scores are read."""
from pathlib import Path
import ast,json,re,time
from validation_clock import ids,promote,when
from forecast import SHORT
R=Path(__file__).resolve().parent;L=R.parent;X=Path('/app/work/contrast')
def main():
    start=when();mins=json.loads((R/'selection_protocol.json').read_text())['cutoff_minutes'];tag='0zso'
    while not (X/'final_choices.json').is_file():
        age=(time.time()-start)/60
        if age>max(mins.values()):break
        choices={}
        for p in [L/'selection.log',L/'search_selection.log']:
            if not p.exists():continue
            for role,ls in re.findall(r'scale finalists (\w+) (\[[^\n]*?\])',p.read_text()):
                if role not in SHORT or age>=mins[role] or (X/f'locked_{role}.json').is_file():continue
                names=ast.literal_eval(ls);assert isinstance(names,list) and len(names)<=2 and all(n.isalnum() for n in names)
                for n in names:
                    for suff in ['372q','639q','372a','639a']:
                        choices['zyv_'+SHORT[role]+'_'+n+'_sc_'+suff]=(mins[role]-age,n,suff)
        if choices:
            pend,run,done=(ids(st) for st in ['pending','running','done'])
            used=sum(i in choices for i in run)+sum(i in choices and pri==tag for i,(_,pri) in pend.items())
            # One measured scale at a time normally; two slots if the earliest lock is under 23 minutes away.
            capacity=1+int(min(v[0] for v in choices.values())<23)
            avail=[i for i in choices if i in pend and pend[i][1]>tag]
            def order(i):
                left,n,suff=choices[i];pref=i.rsplit('_',1)[0]
                finished=sum(pref+'_'+s in done for s in ['372q','639q','372a','639a'])
                return (left,-finished,suff.endswith('a'),suff,n)
            for i in sorted(avail,key=order)[:max(0,capacity-used)]:promote(pend,i,tag)
        time.sleep(16)
if __name__=='__main__':main()
