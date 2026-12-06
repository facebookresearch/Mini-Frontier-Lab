import argparse,collections,fcntl,hashlib,json,time
from pathlib import Path
from api import ROOT
from selection import evaluate,read,select,snapshot,qualified,bhash
from sharedhash import digest
def weigh(rows):
    broken=set()
    slow=collections.defaultdict(list)
    duplicate_outcomes=[]
    for p in (ROOT/'final-stability').glob('batch*/check_results/*/task.json'):
        v=read(p,{})
        if not v or v.get('infra_error') or qualified(v):continue
        t=Path(v['path']);n=v['task'];broken.add((n,bhash(t)))
        exe=t/'solution'/n
        cases=t/'tests/cases.py'
        logs='\n'.join(f.read_text(errors='replace')[-1700:] for f in p.parent.rglob('test-output.txt') if 'oracle' in str(f))
        if exe.is_file() and cases.is_file() and 'timed out after 25 seconds' in logs:
            slow[n].append((hashlib.sha256(exe.read_bytes()).hexdigest(),cases.read_text().strip()))
    evidence=collections.Counter()
    for r in rows:
        if r['flags']:continue
        n,k=r['name'],r['key'];t=Path(r['path'])
        if (n,r['behavior']) in broken:
            r['flags'].append('identical-unstable-recheck');continue
        if slow.get(n) and (t/'solution'/n).is_file() and (t/'tests/cases.py').is_file() and 'COMMAND_TIMEOUT = 25\n' in (t/'tests/verify.py').read_text():
            sig=hashlib.sha256((t/'solution'/n).read_bytes()).hexdigest()
            case=(t/'tests/cases.py').read_text()
            if any(sig==old and prior in case for old,prior in slow[n]):
                r['flags'].append('identical-stress-timeout');continue
        qa=read(ROOT/'qa'/n/(k+'.json'),{})
        if qa.get('decision')!='accept':
            r['flags'].append('quality-not-accepted');continue
        peer=qa.get('reviewer')=='Qwen frozen content review' and r['extra_quality']!='accept'
        sc=read(ROOT/'qscreen'/n/k/'result.json',{})
        grades={int(p.parent.name.split('-')[-1]):read(p)['revised_reward'] for p in (ROOT/'equal-public-replays'/n/k).glob('seed-*/grade.json')}
        different=[v for seed,v in grades.items() if 1<=seed<=4 and r['samples'][seed-1] not in ('S','F')]
        if r['samples'].count('F')<2:
            if peer:r['score']*=0.84
            if sc.get('reward')==1:
                r['score']-=0.18
                evidence['one-response-solutions']+=1
            if different:
                r['score']+=0.083*(different.count(0)-different.count(1))
                evidence['comparable-prior-submissions']+=len(different)
        r['score']=round(r['score'],6)
    return rows,broken,evidence
def main():
    a=argparse.ArgumentParser();a.add_argument('--publish',action='store_true');args=a.parse_args()
    folder=ROOT/'selection'
    if args.publish:
        lock=(folder/'publisher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
        rows=evaluate()
    else:rows=read(folder/'rows.json',[])
    rows,broken,evidence=weigh(rows)
    chosen=select(rows)
    old=read(folder/'published.json',[])
    print('mechanically admitted distinct names',len({r['name'] for r in rows}),'eligible',len({r['name'] for r in rows if not r['flags']}),'chosen',len(chosen),'observed unstable snapshots',len(broken),'comparative evidence',dict(evidence),'changed names',len({r['name'] for r in old}^{r['name'] for r in chosen}),flush=True)
    if args.publish:
        snapshot(chosen)
        for name,records in [('chosen',chosen),('rows',rows)]:
            p=folder/(name+'.publish-next');p.write_text(json.dumps(records));p.replace(folder/(name+'.json'))
        print('Published immutable receipt-verified task folders',flush=True)
if __name__=='__main__':main()
