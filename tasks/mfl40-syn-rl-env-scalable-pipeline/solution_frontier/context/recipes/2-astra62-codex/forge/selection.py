import argparse
from collections import Counter,defaultdict
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import time
import tomllib
from api import ROOT
from rollstats import getstats
from sharedhash import digest
OUT=Path('/app/output/tasks')
def read(path, default=None):
    if not path.is_file():return default
    try:return json.loads(path.read_text())
    except (ValueError,OSError):return default
def qualified(r):
    return bool(r and r.get('admitted') and r.get('oracle')==[1,1] and r.get('nop')==[0,0] and r.get('regrade')==[1] and r.get('oracle_exit_codes')==[0,0] and r.get('probes',{}).get('touch')==0 and not r.get('probe_pass') and not r.get('errors') and r.get('cleanup_ok'))
def bhash(t):
    h=hashlib.sha256()
    for x in sorted(t.rglob('*')):
        if x.is_file() and x.name not in ('instruction.md','task.toml'):
            h.update(str(x.relative_to(t)).encode()+b'\0');h.update(hashlib.sha256(x.read_bytes()).digest())
    return h.hexdigest()
def taghash(t):
    h=hashlib.sha256()
    for x in sorted(t.rglob('*')):
        if x.is_file():
            h.update(str(x.relative_to(t)).encode()+b'\0');h.update(hashlib.sha256(x.read_bytes()).digest())
    return h.hexdigest()
def meta(t):
    files=[p for p in t.rglob('*') if p.is_file()]
    issues=[]
    if len(files)>200 or sum(p.stat().st_size for p in files)>5000000:issues.append('size')
    if any(p.is_symlink() for p in t.rglob('*')):issues.append('symlink')
    cfg=tomllib.loads((t/'task.toml').read_text());env=cfg.get('environment',{})
    if not all(0<cfg[sec]['timeout_sec']<=14400 for sec in ('verifier','agent')) or not 0<env['cpus']<=4 or not 0<env['memory_mb']<=16384 or env.get('gpus',0)!=0:issues.append('limits')
    if not all(os.access(t/which,os.X_OK) for which in ('solution/solve.sh','tests/test.sh')):issues.append('shell-mode')
    # Only package declarations/installations are dependencies; interpreter ranges specify compatible versions.
    try:
        for p in (t/'environment').rglob('pyproject.toml'):
            y=tomllib.loads(p.read_text());req=list(y.get('build-system',{}).get('requires',[]))+list(y.get('project',{}).get('dependencies',[]))
            if any(isinstance(s,str) and '==' not in s for s in req):issues.append('unversioned-Python-manifest')
        for p in (t/'environment').rglob('requirements*.txt'):
            for line in p.read_text().splitlines():
                s=line.strip().split('#')[0].strip()
                if s and not s.startswith('-') and '==' not in s:issues.append('unversioned-Python-manifest');break
        for line in (t/'environment/Dockerfile').read_text().splitlines():
            if re.search(r'\bpip[3]?\s+install\b',line):
                words=shlex.split(re.split(r'\bpip[3]?\s+install\b',line,1)[1])
                for tok in words:
                    if not tok.startswith('-') and '==' not in tok:issues.append('unversioned-pip');break
    except (ValueError,UnicodeError):issues.append('invalid-Python-manifest')
    return sorted(set(issues)),len(files),sum(p.stat().st_size for p in files)
def receipt_index():
    d=ROOT/'selection';d.mkdir(exist_ok=True)
    cache=read(d/'hash-cache.json',{})
    versions={}
    for rep in sorted((ROOT/'admissions').glob('set-*/check_results/*/task.json')):
        r=read(rep)
        if not qualified(r):continue
        path=rep.parents[2]/'tasks'/r['task']
        if not path.exists():continue
        official=r['task_sha256']
        if official not in cache:
            cap,n,sz=meta(path)
            cache[official]=[digest(path),bhash(path),cap,n,sz]
        key,behavior,pins,n,sz=cache[official]
        versions[r['task'],key]=dict(path=str(path),receipt=str(rep),official=official,behavior=behavior,pins=pins,files=n,bytes=sz)
    tmp=d/'hash-cache.new';tmp.write_text(json.dumps(cache));tmp.replace(d/'hash-cache.json')
    return versions
def sample_behavior(stats):
    found=defaultdict(dict);seen=set()
    for f in (ROOT/'registry').glob('*.json'):
        r=read(f,{})
        if not r:continue
        n,k=r['task'],r['digest']
        if (n,k) in seen or (n,k) not in stats:continue
        batch=f.stem[:-(len(n)+1)];t=ROOT/'studies'/batch/'original'/n
        if (t/'task.toml').exists():
            found[n,bhash(t)][k]=stats[n,k];seen.add((n,k))
    return found
def flags_for(n,k,v):
    flags=set(v['pins']);qa=read(ROOT/'qa'/n/(k+'.json'),{})
    if qa.get('decision')!='accept':flags.add('qa_'+str(qa.get('decision','pending')))
    co=read(ROOT/'contracts'/n/k/'report.json',{})
    if co.get('decision')=='repair':flags.add('assembled-contract')
    d=read(ROOT/'differentials'/n/k/'verdict.json',{});b=read(ROOT/'blind'/n/k/'verdict.json',{})
    if d.get('verdict') in ('ambiguous_ticket','reference_or_fixture_bug'):flags.add('demonstrated-disagreement')
    if b.get('classification') in ('reference_defect','ticket_ambiguity'):flags.add('known-answer-disagreement')
    if read(ROOT/'public-check'/n/k/'verdict.json',{}).get('decision')=='broken_claim':flags.add('broken-public-command')
    if (ROOT/'specific-findings'/n/(k+'.txt')).is_file():flags.add('observed-defect')
    mt=read(ROOT/'mutation-check'/n/k/'result.json',{})
    if mt.get('status')=='verified_gap':flags.add('verified-coverage-gap')
    if any((ROOT/'cross-inputs'/n/k).glob('pass-*/installed')) or (ROOT/'line-coverage'/n/k/'probe/new-case/installed').is_file():
        flags.add('confirmed-missing-regression')
    for area in ('tickets','hygiene'):
        p=ROOT/area/n/k/'done'
        if p.is_file() and re.fullmatch('[a-f0-9]{64}',p.read_text().strip()):flags.add('corrected-ticket')
    up=ROOT/'upgrades'/n/k/'reason.txt'
    if up.is_file() and up.read_text().splitlines()[0] in ('quality','blind','observed','contract','public','differential'):flags.add('underlying-repair')
    return flags,qa,co,d,b,mt
def logit(p):return math.log(p/(1-p))
def beta_predict(a,b):
    tot=math.prod(a+b+i for i in range(4))
    return 1-(math.prod(b+i for i in range(4))+4*a*math.prod(b+i for i in range(3)))/tot
def evaluate():
    vs=receipt_index();stats=getstats();sib=sample_behavior(stats)
    types={p.name:p.read_text().strip() for p in (ROOT/'queue').iterdir()}
    latest={p.name:digest(p) for p in (ROOT/'admitted').iterdir() if not p.name.startswith('.') and (p/'task.toml').is_file()}
    measured=defaultdict(Counter);overall=Counter()
    for (n,k),v in stats.items():measured[types.get(n)].update(v.values());overall.update(v.values())
    pbase=(overall['F']+6)/(overall['F']+overall['S']+12)
    rows=[]
    for (n,k),record in vs.items():
        typ=types.get(n,'');flags,qa,co,d,bl,mt=flags_for(n,k,record)
        res=stats.get((n,k),{});nf=sum(z=='F' for z in res.values());ns=sum(z=='S' for z in res.values())
        if ns>=3:flags.add('sampled-three-solves')
        dr=read(ROOT/'desk'/n/k/'result.json',{}).get('reward')
        diff=d.get('verdict','')
        desk_reason=d.get('evidence','')
        family=measured[typ]
        pf=(family['F']+14*pbase)/(family['S']+family['F']+14)
        level=(qa.get('difficulty',3)+co.get('depth',qa.get('difficulty',3)))/2
        odds=0.65*logit(pf)+0.35*logit(0.56)+0.38*(level-3)
        if dr==0:odds+=0.74 if diff=='independent_solver_bug' else 0.43
        if dr==1:odds-=0.85
        if bl.get('classification')=='agreement':odds+=0.04
        if typ in ('source_prompt','plan_prompt'):odds+=0.10
        if len(list((ROOT/'upgrades'/n).glob('*/finished'))) and k==latest.get(n):
            for f in (ROOT/'upgrades'/n).glob('*/finished'):
                if f.read_text().strip()==k and (f.parent/'reason.txt').is_file() and (f.parent/'reason.txt').read_text().startswith('hard'):odds+=0.18;break
        for h,other in sib.get((n,record['behavior']),{}).items():
            if h!=k:
                ov=list(other.values());odds+=max(-0.60,min(0.60,0.21*(ov.count('F')-ov.count('S'))))
        replay=[read(p,{}) for p in (ROOT/'rollout-replays'/n/k).glob('upgrade-*/cross-grade.json')]
        regression=read(ROOT/'regress-upgrades'/n/k/'outcome.json',{})
        if any(p.get('revised_replay_reward')==1 for p in replay):
            odds-=0.66
        elif replay and dr!=1:
            odds+=0.15
        if regression.get('previous_independent')==1 and regression.get('previous_reference')==1:
            odds-=0.38
        if any(p.read_text().strip()==k for p in (ROOT/'cross-inputs'/n).glob('*/*/installed')):
            odds+=0.24
        m=1/(1+math.exp(-odds));a=3.2*m+nf;b=3.2*(1-m)+ns
        chance=beta_predict(a,b)
        score=chance+0.036*(co.get('decision')=='accept')+0.021*(diff=='independent_solver_bug')+0.015*(mt.get('status')=='covered')+0.012*(k==latest.get(n))
        if nf>=2 and ns<=2:score+=0.38
        if k!=latest.get(n) and nf<2:score-=0.14
        seq=''.join(res.get(i,'.') for i in range(1,5))
        rows.append(dict(name=n,key=k,kind=typ,latest=k==latest.get(n),flags=sorted(flags),depth=level,quality=qa.get('decision'),extra_quality=co.get('decision'),desk=dr,disagreement=diff,mutation=mt.get('status'),samples=seq,score=round(score,5),**record))
    return rows
def dedup():
    pairs=set()
    for f in (ROOT/'full-pairs').glob('*.json'):
        v=read(f,{})
        if v.get('same_core'):pairs.add(tuple(sorted((v['a'],v['b']))))
    for f in (ROOT/'manual-pairs').glob('*.json'):
        v=read(f,{})
        if v.get('same_core'):pairs.add(tuple(sorted((v['a'],v['b']))))
    return pairs
def select(rows,limit=400):
    forbidden=defaultdict(set)
    for n,m in dedup():forbidden[n].add(m);forbidden[m].add(n)
    chosen=[];names=set()
    for r in sorted(rows,key=lambda r:(-r['score'],r['name'],r['key'])):
        n=r['name']
        if r['flags'] or n in names or names&forbidden[n]:continue
        chosen.append(r);names.add(n)
        if len(chosen)>=limit:break
    return chosen
def snapshot(chosen):
    if not (ROOT/'managed-output').exists():raise RuntimeError('stop auto-publishing before selecting a final snapshot')
    stage=ROOT/'selection'/('tasks-'+str(time.time_ns()))
    stage.mkdir()
    for r in chosen:
        t=stage/r['name'];shutil.copytree(r['path'],t)
        if digest(t)!=r['key'] or taghash(t)!=r['official']:raise RuntimeError(f"receipt hash mismatch {t.name}")
        cap,n,size=meta(t)
        if cap:raise ValueError(f'{t.name}: {cap}')
    if not 0<len(chosen)<=400:raise ValueError('invalid selected count')
    libc=ctypes.CDLL(None,use_errno=True)
    retired=stage/'.previous'
    retired.mkdir()
    wanted={r['name'] for r in chosen}
    # The image-supplied parent directory is a lower overlay layer. Exchange only our upper-layer task folders.
    for t in list(OUT.iterdir()):
        if t.name not in wanted:
            os.rename(t,retired/t.name)
    for r in chosen:
        src=stage/r['name'];dst=OUT/r['name']
        if not dst.exists():
            os.rename(src,dst)
        elif digest(dst)!=r['key'] or taghash(dst)!=r['official']:
            if libc.renameat2(-100,os.fsencode(src),-100,os.fsencode(dst),2):
                err=ctypes.get_errno();raise OSError(err,os.strerror(err))
    if {p.name for p in OUT.iterdir()}!=wanted:raise RuntimeError('delivered name set changed')
    receipt=ROOT/'selection'/'published.json';tmp=receipt.with_suffix('.new');tmp.write_text(json.dumps(chosen));tmp.replace(receipt)
def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--publish',action='store_true');args=a.parse_args()
    rows=evaluate();sel=select(rows)
    out=ROOT/'selection'
    (out/'rows.json').write_text(json.dumps(rows));(out/'chosen.json').write_text(json.dumps(sel))
    N={r['name'] for r in rows}
    curr=[r for r in rows if r['latest']]
    print('passed at least once',len(N),'latest with primary QA',Counter(r['quality'] for r in curr),'latest other review',Counter(r['extra_quality'] for r in curr))
    print('eligible distinct selection',len(sel),'types',dict(Counter(r['kind'] for r in sel)),'selected direct checks',dict(Counter(r['desk'] for r in sel)))
    print('local Qwen selected exact',Counter(x for r in sel for x in r['samples'] if x!='.'),'tasks with at least two finished failures',sum(r['samples'].count('F')>=2 for r in sel),'all four finished',sum(len(r['samples'].replace('.','').replace('U',''))==4 for r in sel))
    print('excluded current issues',dict(Counter(f for r in curr for f in r['flags'])))
    if args.publish:snapshot(sel);print('published',len(sel))
if __name__=='__main__':main()
