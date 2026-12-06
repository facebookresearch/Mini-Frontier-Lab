"""Score a completed, already-requested public screen as soon as its generation is atomically published.
No arithmetic rows, unlocked confirmations, reserved questions, or audit outputs can enter this worker."""
from ops import *
from study import judge_ids
def main():
    s2c={s:c for c,s in SHORT.items()}
    while not (X/'final_choices.json').exists():
        jobs=[]
        for f in G.glob('zyv_*q.jsonl'):
            name=f.stem;parts=name.split('_')
            if len(parts)!=5:continue
            _,s,n,phase,seed=parts
            if s not in s2c or phase not in ('sc','cf'):continue
            rep=1 if phase=='sc' else 3
            if phase=='cf':
                lock=X/f'locked_{s2c[s]}.json'
                try:ok=n in json.loads(lock.read_text())['finalists']+['base','prompt']
                except (OSError,ValueError):ok=False
                if not ok:continue
            dest=J/(name+'.jsonl');m=J/(name+'.rep')
            if dest.exists() and m.is_file() and int(m.read_text() or '0')>=rep:continue
            jobs.append((0 if phase=='cf' else 1,0 if n in ('base','prompt') else 1,f.stat().st_mtime,name,rep))
        if jobs:
            _,_,_,name,rep=min(jobs);judge_ids([name],rep)
        else:time.sleep(7)
if __name__=='__main__':main()
