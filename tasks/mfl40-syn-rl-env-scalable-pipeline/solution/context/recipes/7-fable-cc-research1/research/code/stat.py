"""Funnel per method: drafts, candidates, admitted, blind coverage, prune status, own-judge verdicts, 27B agent results."""
import json,glob,collections,re,hashlib,sys
from pathlib import Path
R=Path('/tmp/forge'); C=R/'candidates'
def jl(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None
def idg(task):
    h=hashlib.sha256(); h.update((task/"instruction.md").read_bytes())
    for p in sorted((task/"environment").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def dgf(task):
    h=hashlib.sha256()
    for p in sorted(task.rglob("*")):
        if p.is_file(): h.update(str(p.relative_to(task)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]
meth={}
for f in glob.glob(str(R/'meta/*.json')):
    m=jl(f)
    if m: meth[m['slug']]={'raw_a1':'A1','raw_a2':'A2','rawperf':'perf','plan':'plan','raw_x1':'A1x','raw_a3':'A3'}.get(m['method'],m['method'])
rows=collections.defaultdict(collections.Counter)
drafts={'A1':'raw_a1','A2':'raw_a2','perf':'rawperf','plan':'rawplan','A1x':'raw_x1','A3':'raw_a3'}
for k,d in drafts.items(): rows[k]['drafts']=len(list((R/d).glob('*.txt'))) if (R/d).exists() else 0
ag=collections.defaultdict(list)
for f in glob.glob(str(R/'ag/*.json')):
    r=jl(f)
    if r: ag[r['slug']].append(r)
detail=[]
for d in sorted(C.iterdir()):
    s=d.name
    if not d.is_dir() or not (d/'instruction.md').exists(): continue
    m=meth.get(s,'?'); c=rows[m]
    if (R/'progress'/f'{s}.drop').exists(): c['dropped']+=1; continue
    c['cand']+=1
    ad=jl(R/'adm'/f'{s}.json')
    if ad and ad.get('ok'): c['adm_ok']+=1
    elif ad: c['adm_bad']+=1
    ci=idg(d)
    recs=[jl(f) for f in glob.glob(str(R/'cov'/f'{s}.*.json'))]
    recs=[r for r in recs if r and r.get('idg')==ci and r.get('cases')]
    dr=[r for r in recs if '/d/' in (r.get('prog') or '')]; qr=[r for r in recs if '/q/' in (r.get('prog') or '')]
    if dr:
        c['blind_d_tasks']+=1; c['blind_d_solves']+=len(dr); c['blind_d_pass']+=sum(1 for r in dr if r['ok']); c['d_any_full']+=any(r['ok'] for r in dr)
    if qr:
        c['blind_q_tasks']+=1; c['blind_q_solves']+=len(qr); c['blind_q_pass']+=sum(1 for r in qr if r['ok']); c['q_any_full']+=any(r['ok'] for r in qr)
    pr=jl(R/'prune'/f'{s}.json')
    if pr: c['prune_'+pr['status']]+=1
    js=[jl(f) for f in sorted(glob.glob(str(R/'judge'/f'{s}.*.json')))]
    js=[j for j in js if j]
    if js:
        c['judged']+=1
        if js[0].get('ok'): c['judge_first_ok']+=1
        last=js[-1]
        if last.get('idg')==ci:
            c['judge_cur']+=1; c['judge_cur_ok']+=bool(last.get('ok'))
    nfix=len([f for f in glob.glob(str(R/'progress'/f'{s}.fix*')) if (jl(f) or {}).get('changed')])
    if nfix: c['fixed']+=1
    a=ag.get(s,[])
    fin=[r for r in a if r['resolved'] or r['finished_failure']]
    if fin:
        c['ag_tasks']+=1; c['ag_attempts']+=len(fin); c['ag_resolved']+=sum(1 for r in fin if r['resolved'])
    detail.append((m,s,len(dr),sum(r['ok'] for r in dr),len(qr),sum(r['ok'] for r in qr),pr['status'] if pr else '-',(js[-1].get('ok') if js else None),len(fin),sum(1 for r in fin if r['resolved'])))
keys=['drafts','cand','dropped','adm_ok','adm_bad','blind_d_tasks','blind_d_solves','blind_d_pass','d_any_full','blind_q_tasks','blind_q_solves','blind_q_pass','q_any_full','prune_covered','prune_pruned','prune_gap','prune_perf-uncovered','judged','judge_first_ok','judge_cur','judge_cur_ok','fixed','ag_tasks','ag_attempts','ag_resolved']
ms=[m for m in ['A1','A2','A3','perf','plan','?'] if m in rows]
print("%-20s"%"" + "".join("%8s"%m for m in ms))
for k in keys: print("%-20s"%k + "".join("%8s"%rows[m][k] for m in ms))
if len(sys.argv)>1:
    for r in detail: print(r)
