"""After each finalist lock, move unrelated queued work behind still-live comparisons.
No data, scores, running jobs, required controls, or selected confirmations are changed."""
import json,time,re,collections
from pathlib import Path
from fit_clock import branch,role
from forecast import SHORT
X=Path('/app/work/contrast');Q=X.parent/'q'
def raw_owner(i):
    # These files are consumed only by the named character. Never defer shared source
    # generation, the historical backbone, a stock confirmation, or an audit control.
    for rx in [r'zyroll(?:syn)?_(pir|but|sci|eng|poe)[0-9]+',
               r'zyerr(?:actor|fix)_(pir|poe)_[0-9]+(?:_[0-9]+)?',
               r'zyrank_score_(pir|but|sci|eng|poe)',
               r'zyklaudit_(but|sci)_(?:base|klplus|klminus)_(?:human|num)',
               r'zyfork(?:root|leaf)_fork0?_(pir|sci|eng)[0-9]+(?:_[0-9]+)?',
               r'zyc_(?:cue1|dh|density)_(pir|but|sci|eng|poe)',
               r'zyhs(?:dev|syn)_(sci|eng)[0-9]+',
               r'zycopy_(?:syn|dev)_(sci|eng|pir)_[0-9]+']:
        m=re.fullmatch(rx,i)
        if m:return m[1]
    return None
def defer_raw():
    locked={s for c,s in SHORT.items() if (X/f'locked_{c}.json').is_file()}
    moved=[]
    for f in (Q/'pending').glob('*.json'):
        pr,i=f.stem.split('_',1)
        if pr<'9z' and raw_owner(i) in locked:
            try:f.rename(f.with_name('9z_'+i+'.json'));moved.append(i)
            except FileNotFoundError:pass
    if moved:print(time.strftime('%H:%M:%SZ',time.gmtime()),'deferred character-specific data after lock:',', '.join(sorted(moved)),flush=True)
    return moved
def main():
    while not (X/'final_choices.json').exists():
        locked={s for c,s in SHORT.items() if (X/f'locked_{c}.json').is_file()}
        if locked:
            defer_raw()
            deferred=[]
            for f in (Q/'pending').glob('*.json'):
                pr,i=f.stem.split('_',1)
                if pr>='9z':continue
                m=re.fullmatch(r'zyv_([a-z]{3})_([A-Za-z0-9]+)_sc_([0-9]+[qa])',i)
                inactive=(m and m[1] in locked and m[2] not in ('base','prompt')) or (role(i) in locked and branch(i))
                if inactive:
                    try:f.rename(f.with_name('9z_'+i+'.json'))
                    except FileNotFoundError:continue
                    deferred.append(i)
            if deferred:print(time.strftime('%H:%M:%SZ',time.gmtime()),'deferred after lock:',', '.join(sorted(deferred)),flush=True)
        time.sleep(36)
if __name__=='__main__':
    import sys
    if '--data-once' in sys.argv:defer_raw()
    else:main()
