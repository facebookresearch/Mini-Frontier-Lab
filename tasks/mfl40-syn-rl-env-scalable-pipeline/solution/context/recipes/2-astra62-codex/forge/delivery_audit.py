"""Read-only evidence check of exactly the deliverable the grader collects."""
import collections,hashlib,json,os,subprocess,sys,time,tomllib
from pathlib import Path
from api import ROOT
from selection import qualified,meta,taghash,dedup
from sharedhash import digest
from rollstats import getstats
D=Path('/app/output/tasks')
manifest=json.loads((ROOT/'selection/published.json').read_text());by_name={v['name']:v for v in manifest}
assert set(by_name)=={p.name for p in D.iterdir()} and 0<len(by_name)<=400
assert {p.name for p in D.parent.iterdir()}=={'tasks'}
fmt=subprocess.run(['python3','/opt/rsi/check_submission.py'],text=True,capture_output=True,check=True)
report=json.loads(fmt.stdout.splitlines()[-1])
assert report['folders']==report['format_ok']==len(manifest) and report['ignored_beyond_cap']==0
by_receipt=collections.Counter();largest=most_files=0;largest_name=most_name='';files_total=size_total=0
images=collections.Counter();filesigns={};profiles=collections.Counter();kind=collections.Counter();modes=collections.Counter()
for name,v in by_name.items():
    p=D/name;q=Path(v['receipt'])
    r=json.loads(q.read_text()); assert qualified(r) and r['task']==name
    assert r['task_sha256']==v['official']==taghash(p) and digest(p)==v['key']
    assert taghash(Path(v['path']))==r['task_sha256']
    flags,n,size=meta(p);assert not flags and n<=200 and size<=5_000_000
    assert (p/'solution/solve.sh').is_file() and (p/'tests/test.sh').is_file()
    assert '/logs/verifier/reward.txt' in (p/'tests/test.sh').read_text()
    qa=json.loads((ROOT/'qa'/name/(v['key']+'.json')).read_text())
    assert qa['decision']=='accept'
    by_receipt['official']+=1;files_total+=n;size_total+=size
    if n>most_files:most_files=n;most_name=name
    if size>largest:largest=size;largest_name=name
    bases=[line.strip().split()[1] for line in (p/'environment/Dockerfile').read_text().splitlines() if line.lower().startswith('from ')]
    assert len(bases)==1;images[bases[0]]+=1
    cfg=tomllib.loads((p/'task.toml').read_text())
    modes[(cfg['agent']['timeout_sec'],cfg['verifier']['timeout_sec'],cfg['environment']['cpus'],cfg['environment']['memory_mb'])]+=1
    kind[v['kind']]+=1
assert not [(a,b) for a,b in dedup() if a in by_name and b in by_name]
def encode(c):return {str(k):v for k,v in c.items()}
# Reconcile recorded Qwen results with both the immutable snapshots and the seeds in the actual rollout plan.
samples=collections.defaultdict(dict);sourcelist=collections.defaultdict(list)
for d in (ROOT/'studies').iterdir():
    planfile=d/'samples/run/plan.json'
    if not planfile.is_file():continue
    plan=json.loads(planfile.read_text());arr=plan['attempts']
    for row in arr:
        n=row['task_id']
        if n not in by_name:continue
        reg=ROOT/'registry'/(d.name+'-'+n+'.json')
        if not reg.is_file():continue
        j=json.loads(reg.read_text())
        if j['digest']!=by_name[n]['key']:continue
        assert digest(d/'original'/n)==j['digest']
        path=d/'samples/run'/row['attempt_id']/'result.json'
        if not path.is_file():continue
        result=json.loads(path.read_text());seed=int(row['seed'])
        assert result['task_id']==n and int(result['seed'])==seed
        x=result.get('agent_exit');cat=result.get('category')
        if cat=='resolved':out='S'
        elif cat=='unresolved' and (x in ('Submitted','LimitsExceeded') or (x=='RepeatedFormatError' and result.get('format_error_at_token_cap'))):out='F'
        else:out='U'
        sourcelist[n,seed].append(str(path))
        if seed in samples[n]:assert samples[n][seed]==out
        samples[n][seed]=out
ss={n:''.join(samples[n].get(i,'.') for i in range(1,5)) for n in by_name}
cnt=collections.Counter(char for seq in ss.values() for char in seq)
finish=lambda s:s.count('F')+s.count('S')
report.update(mechanical=len(by_name),max_files=most_files,max_files_name=most_name,max_bytes=largest,max_bytes_name=largest_name,total_files=files_total,total_bytes=size_total,bases=encode(images),limits=encode(modes),families=encode(kind),sample_success=cnt['S'],sample_finished_fail=cnt['F'],sample_other_ended=cnt['U'],sample_tasks_with_finished=sum(finish(s)>0 for s in ss.values()),sample_all_four=sum(finish(s)==4 for s in ss.values()),sample_two_failures=sum(s.count('F')>=2 for s in ss.values()),sample_complete_rule=sum(finish(s)==4 and s.count('F')>=2 for s in ss.values()),official_rechecks=0,other_qwen_records=sum(len(v)>1 for v in sourcelist.values()))
extra=ROOT/'final-stability'
rp=set()
for file in extra.glob('batch-*/check_results/*/task.json'):
    res=json.loads(file.read_text())
    if res['task'] in by_name and res['task_sha256']==by_name[res['task']]['official'] and qualified(res):
        rp.add(res['task'])
report['official_rechecks']=len(rp)
stage=ROOT/'delivery-audits';stage.mkdir(exist_ok=True)
stamp=str(time.time_ns())
(stage/(stamp+'.json')).write_text(json.dumps({'summary':report,'samples':ss},indent=2))
print(json.dumps(report,sort_keys=True))
