"""A job inventory for the stock confirmation and audit. Does not read scores or completions."""
import json
from pathlib import Path
from forecast import SHORT
from validation_clock import ids
Q=Path('/app/work/q');X=Q.parent/'contrast';R=Path('/var/log/rsi/results')
def snapshot():
    done=ids('done');want=set();locked={};chosen={}
    for c,s in SHORT.items():
        p=X/f'locked_{c}.json'
        if p.is_file():
            ns=json.loads(p.read_text())['finalists'];locked[c]=ns
            want.update(f'zyv_{s}_{n}_cf_{seed}{kind}' for n in ns if n!='base'
                        for seed in [872,1093] for kind in 'qa')
        p=X/f'selected_{c}.json'
        if p.is_file():chosen[c]=json.loads(p.read_text())['selected']
    controls=sum(i.startswith('zyaudit_') and '_file_' not in i for i in done)
    file=sum(i.startswith('zyaudit_') and '_file_' in i for i in done)
    judge=sum(1 for p in (Q.parent/'judged').glob('zyaudit_*q.rep'))
    return dict(locked=locked,chosen=chosen,report=(R/'audit.json').is_file(),checks=(R/'final_checks.json').is_file(),
                installed=(X/'final_choices.json').is_file(),stock_done=len(want&done.keys()),stock_target=len(want),
                audit_controls=controls,audit_file=file,audit_scored=judge)
if __name__=='__main__':print(json.dumps(snapshot()))
