"""Numbers for REPORT section 3.6 (late methods), computed from logs and records.  python3 late_numbers.py -> JSON"""
import json, glob, os, re, collections
from pathlib import Path
import state
ROOT=Path('/tmp/forge'); st=state.load()
out={}
log=(ROOT/'logs/p2.log').read_text() if (ROOT/'logs/p2.log').exists() else ''
out['P2_PRUNED']=len(re.findall(r'^\S+ \S+ (?:kept-hard|gap) uncovered \d+ cited',log,flags=re.M))
out['P2_SKIP']=len(re.findall(r' SKIP: ',log))
out['P2_FAILED']=len(glob.glob(str(ROOT/'progress/*.p2_failed')))
p2=[os.path.basename(f)[:-3] for f in glob.glob(str(ROOT/'progress/*.p2'))]
out['P2_LEFT']=len(p2)
out['P2_ADM']=sum(1 for s in p2 if s in st and st[s]['adm'])
out['P2_JOK']=sum(1 for s in p2 if s in st and st[s]['jok'] is True)
out['P2_JREJ']=sum(1 for s in p2 if s in st and st[s]['jok'] is False)
out['P2_REPRUNED']=sum(1 for s in p2 if (state.jload(ROOT/'prune'/f'{s}.json') or {}).get('status')=='pruned')
pm=(ROOT/'logs/plan_mat.log').read_text() if (ROOT/'logs/plan_mat.log').exists() else ''
out['PM_OK']=len(set(re.findall(r'^\S+ (\S+) ok \d+ instances',pm,flags=re.M)))
out['PM_RESTORED']=len(set(re.findall(r'^\S+ (\S+) RESTORED',pm,flags=re.M)))
out['PM_SKIP']=len(glob.glob(str(ROOT/'progress/*.planmat_skip')))-out['PM_RESTORED']
plan=[c for c in st.values() if c['plan']]
out['PLAN_CAND']=len(plan); out['PLAN_ADM']=sum(1 for c in plan if c['adm'])
out['PLAN_DRAFTS']=len(glob.glob(str(ROOT/'rawplan/*.txt')))
briefs2=set(l.split('|')[1] for l in (ROOT/'briefs_plan2.txt').read_text().splitlines() if l.count('|')>=2)
out['PLAN2_BRIEFS']=len(briefs2)
out['PLAN2_DRAFTS']=sum(1 for s in briefs2 if (ROOT/'rawplan'/f'{s}.txt').exists())
out['PLAN2_CAND']=sum(1 for c in plan if c['slug'] in briefs2)
out['PLAN1_CAND']=len(plan)-out['PLAN2_CAND']
def blind(c): return 'pass' if (c['qf'] or c['df']) else ('fail' if (c['qn']+c['dn'])>0 else 'none')
b=collections.Counter(blind(c) for c in plan if c['adm'])
out['PLAN_BLIND_PASS']=b['pass']; out['PLAN_BLIND_FAIL']=b['fail']; out['PLAN_BLIND_NONE']=b['none']
out['PLAN_JOK']=sum(1 for c in plan if c['adm'] and c['jok'] is True); out['PLAN_JREJ']=sum(1 for c in plan if c['adm'] and c['jok'] is False)
# 27B on plan tasks by blind outcome (finished attempts, any version)
ag=collections.defaultdict(list)
for f in glob.glob(str(ROOT/'ag/*.json')):
    j=state.jload(f)
    if j and (j.get('resolved') or j.get('finished_failure')): ag[j['slug']].append(bool(j['resolved']))
for k in ('pass','fail','none'):
    a=[r for c in plan for r in ag.get(c['slug'],[]) if blind(c)==k]
    out[f'PLAN_AG_{k.upper()}']=f"{sum(a)} of {len(a)} finished attempts resolved" if a else "no finished attempt"
# 27B finished attempts by class (same class rule as report_tables.py)
def klass(slug,snapdir):
    c=st.get(slug)
    if c and c['plan']: return 'plan'
    pr=state.jload(ROOT/snapdir/f'{slug}.json')
    if not pr: return 'nocov'
    s=pr['status']
    if s in ('covered','perf-uncovered'):
        k='covpass' if (pr.get('full_before') or 0)>0 else 'covnopass'
        return k+('_mined' if pr.get('mined') else '')
    if s in ('pruned','p2-pruned'): return 'prunedpass' if (pr.get('full_after') or 0)>0 else 'prunednopass'
    return {'kept-hard':'kept','gap':'gap'}.get(s,s)
agc=collections.defaultdict(lambda:[0,0]); agt=collections.defaultdict(lambda:collections.defaultdict(list)); fin=collections.Counter()
for f in glob.glob(str(ROOT/'ag/*.json')):
    j=state.jload(f)
    if not j: continue
    run=j.get('run') or ''
    fin[run+'_all']+=1
    if not (j.get('resolved') or j.get('finished_failure')): continue
    fin[run+'_fin']+=1
    grp='raw' if run in ('r01','r02') else run
    k=klass(j['slug'],'prune_snap_pre_mine' if run in ('r01','r02','r04') else 'prune')
    agc[(grp,k)][0]+=bool(j['resolved']); agc[(grp,k)][1]+=1; agt[(grp,k)][j['slug']].append(bool(j['resolved']))
def fmt(key):
    r,n=agc.get(key,[0,0])
    return f"{r} of {n}" if n else "none finished"
def never(key):
    t=agt.get(key,{})
    return f"{sum(1 for v in t.values() if not any(v))} of {len(t)}"
for name,key in [('AG_RAW_COVPASS',('raw','covpass')),('AG_RAW_KEPT',('raw','kept')),('AG_RAW_PRNP',('raw','prunednopass')),('AG_RAW_COVNP',('raw','covnopass')),
                 ('AG_RAW_GAP',('raw','gap')),('AG_RAW_NOCOV',('raw','nocov')),('AG_R04_COVNP',('r04','covnopass')),('AG_R04_PRNP',('r04','prunednopass')),
                 ('AG_R04_COVPASS',('r04','covpass')),('AG_R05_PLAN',('r05','plan')),('AG_R06_NOPASS',('r06','covnopass_mined')),('AG_R06_PASS',('r06','covpass_mined'))]:
    out[name]=fmt(key); out[name+'_NEVER']=never(key)
hard=[agc.get(('raw',k),[0,0]) for k in ('kept','prunednopass','covnopass')]
out['AG_RAW_HARD']=f"{sum(h[0] for h in hard)} of {sum(h[1] for h in hard)}"
for r in ('r01','r02','r04','r05','r06'): out[f'FIN_{r.upper()}']=f"{fin[r+'_fin']}"
attempts={'r04':None,'r05':None,'r06':None}
for r in attempts:
    try:
        n=sum(1 for l in (ROOT/'ctl'/f'ag_{r}.txt').read_text().split() if l.strip())*2
    except Exception: n=0
    out[f'ATT_{r.upper()}']=str(n)
out['ATT_R02']=str(sum(1 for l in (ROOT/'ctl'/'ag_r02.txt').read_text().split() if l.strip())*2)
# step counts of the plan run r05: finished attempts versus attempts cut by the run's clock
def steps_of(d):
    for p in Path(d).rglob('trajectory.json'):
        try:
            t=json.load(open(p)); msgs=t.get('messages') or [] if isinstance(t,dict) else t
            return sum(1 for m in msgs if isinstance(m,dict) and m.get('role')=='assistant')
        except Exception: return None
    return None
# r04: finished attempts on tasks whose instruction was rewritten at some point versus never rewritten
try:
    _st=state.load(); rw=[0,0]; nr=[0,0]; r4=set()
    for f in glob.glob(str(ROOT/'ag/*.json')):
        j=state.jload(f)
        if not j or j.get('run')!='r04' or not (j.get('resolved') or j.get('finished_failure')): continue
        t=rw if _st.get(j['slug'],{}).get('nchanged') else nr
        t[0]+=bool(j['resolved']); t[1]+=1
    out['R04_REW']=f"{rw[0]} of {rw[1]}"; out['R04_NOREW']=f"{nr[0]} of {nr[1]}"
    sl=[l.strip() for l in (ROOT/'ctl'/'ag_r04.txt').read_text().split() if l.strip()]
    out['R04_TASKS']=str(len(sl)); out['R04_TASKS_REW']=str(sum(1 for x in sl if _st.get(x,{}).get('nchanged')))
except Exception as e:
    out['R04_ERR']=str(e)
finished_keys=set()
for f in glob.glob(str(ROOT/'ag/*.json')):
    j=state.jload(f)
    if j and (j.get('resolved') or j.get('finished_failure')): finished_keys.add((j.get('run') or '',j['slug'],str(j['seed'])))
for r in ('r04','r05','r06'):
    fs=[]; us=[]
    for d in glob.glob(str(ROOT/'samples'/r/'run'/'*--seed-*')):
        n=steps_of(d)
        if n is None: continue
        nm=os.path.basename(d); slug,_,seed=nm.rpartition('--seed-')
        (fs if (r,slug,str(seed)) in finished_keys else us).append(n)
    fs.sort(); us.sort()
    R=r.upper()
    out[f'{R}_FIN_STEPS']=f"{fs[0]} to {fs[-1]} (median {fs[len(fs)//2]})" if fs else "n/a"
    out[f'{R}_UNFIN']=str(len(us)); out[f'{R}_UNFIN_MAX']=str(us[-1]) if us else "n/a"
    out[f'{R}_UNFIN_MED']=str(us[len(us)//2]) if us else "n/a"
    out[f'{R}_UNFIN_LE3']=str(sum(1 for x in us if x<=3)); out[f'{R}_UNFIN_GE60']=str(sum(1 for x in us if x>=60))
# delivered set by class (selected.json is written by final.py at delivery time)
try:
    sel=json.loads((ROOT/'selected.json').read_text())
    h3=[r for r in sel if r['cls'] in ('kept-hard','pruned-nopass','covered-nopass')]
    gp=[r for r in sel if r['cls']=='gap']
    pl=[r for r in sel if r['cls']=='plan']
    ez=[r for r in sel if r['cls'] in ('covered-pass','pruned-pass')]
    nc=[r for r in sel if r['cls']=='nocov']
    def jn(rs): return f"{sum(1 for r in rs if r.get('jok') is True)} accepted and {sum(1 for r in rs if r.get('jok') is False)} rejected"
    out['DEL_N']=str(len(sel)); out['DEL_HARD3']=str(len(h3)); out['DEL_GAP']=str(len(gp)); out['DEL_PLAN']=str(len(pl))
    out['DEL_EASY']=str(len(ez)); out['DEL_NOCOV']=str(len(nc))
    out['DEL_HARD3_J']=jn(h3); out['DEL_GAP_J']=jn(gp); out['DEL_PLAN_J']=jn(pl); out['DEL_EASY_J']=jn(ez)
    out['DEL_KEPT']=str(sum(1 for r in sel if r['cls']=='kept-hard')); out['DEL_PRNP']=str(sum(1 for r in sel if r['cls']=='pruned-nopass'))
    out['DEL_COVNP']=str(sum(1 for r in sel if r['cls']=='covered-nopass'))
    st_all=state.load()
    selset={r['slug'] for r in sel}
    outc=[c for c in st_all.values() if c['adm'] and c['slug'] not in selset]
    dups=set()
    try: dups={l.split()[0] for l in (ROOT/'ctl'/'dropped_dups.txt').read_text().splitlines() if l.strip()}
    except Exception: pass
    out['OUT_N']=str(len(outc)); out['OUT_PLAN']=str(sum(1 for c in outc if c['plan']))
    out['OUT_PLAN_BLINDPASS']=str(sum(1 for c in outc if c['plan'] and (c['qf']>0 or c['df']>0)))
    out['OUT_CLI']=str(sum(1 for c in outc if not c['plan'] and c['slug'] not in dups))
    out['OUT_DUP']=str(sum(1 for c in outc if c['slug'] in dups))
    out['OUT_CLI_NAMES']=", ".join("`%s`"%c['slug'] for c in outc if not c['plan'] and c['slug'] not in dups)
    out['OUT_DUP_NAMES']=", ".join("`%s`"%c['slug'] for c in outc if c['slug'] in dups)
    out['DEL_PLAN_BLINDPASS']=str(sum(1 for r in pl if (st_all[r['slug']]['qf']>0 or st_all[r['slug']]['df']>0)))
    out['POOL_ADM']=str(sum(1 for c in st_all.values() if c['adm']))
    out['NOT_ADM']=str(sum(1 for c in st_all.values() if not c['adm']))
except Exception as e:
    out['DEL_ERR']=str(e)
print(json.dumps(out,indent=1))
