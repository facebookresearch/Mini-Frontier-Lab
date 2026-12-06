"""Emit compact per-candidate and per-attempt receipts plus comparable selection experiments. No generated artifacts exported."""
from live import *
import csv,datetime,math,importlib.util,re
from lintpublic import flags
spec=importlib.util.spec_from_file_location('measures',R/'stat.py');ss=importlib.util.module_from_spec(spec);spec.loader.exec_module(ss)
L=Path('/var/log/rsi/research');E=L/'measurements';E.mkdir(exist_ok=True)
def write(name,rows,fields):
    p=E/(name+'.tsv');q=p.with_suffix('.writing')
    with q.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(rows)
    q.replace(p)
def eligible(s):
    return any(read(R/d/(s+'.json'),{}).get('ok') for d in ['ready-meta','derivedmeta','sealmeta','upmeta','clarifymeta','editmeta','typedmeta','bindingmeta','semmeta','fproofmeta','cardmeta','plaincardmeta','docmeta','sedfastmeta','nrepairmeta','nativemeta','passport'])
from authored_sources import written as reg
def analysis():
    delivery=read(R/'selection/manifest.json',{});rows=delivery.get('rows',[]);sel={r['s']:r for r in rows}
    outcomes=[read(p,{}) for p in (R/'outcomes').glob('*.json')];oo=[];ds=collections.defaultdict(list);full=collections.defaultdict(list);orig_flags={}
    for r in outcomes:
        if not r.get('slug'):continue
        o=r.copy();o['end']=ss.classify(r);o['delivered_exact']=int(sel.get(o['slug'],{}).get('dg')==o.get('dg'))
        o['error']=str(o.get('error',''))[:130];oo.append(o);ds[o['slug']].append(o);full[(o['slug'],o['dg'])].append(o)
    write('attempts',sorted(oo,key=lambda t:(t['slug'],t.get('seed',0),t['batch'])),['slug','method','dg','batch','seed','category','agent_exit','format_error_at_token_cap','end','delivered_exact','error'])
    cand=[];spots={};aud=collections.Counter();evidence=[]
    for p in (R/'ideas').iterdir():
        s=p.name;m=method(s);meta=read(R/'meta'/(s+'.json'),{});a=read(R/'adm'/(s+'.json'),{});q=read(R/'qa'/(s+'.json'),{});rr=read(R/'ready-meta'/(s+'.json'),{});se=read(R/'sealmeta'/(s+'.json'),{});dr=read(R/'derivedmeta'/(s+'.json'),{});up=read(R/'upmeta'/(s+'.json'),{});x=sel.get(s,{});w=read(R/'witness'/s/'oracle.json',{});repl=read(R/'witness'/s/'agent.json',{})
        orig=R/'admitted'/s/'instruction.md';noise=bool(orig.exists() and flags(orig.read_text()));orig_flags[s]=noise
        bc=[read(y,{}) for y in (R/'blind'/s).glob('*.json')]
        clean=read(R/'profiles'/s/(a.get('dg','')+'.json'),{})
        parts=[s,m,int(reg(s)),int(bool(meta)),a.get('ok',''),a.get('dg',''),q.get('a',''),q.get('b',''),q.get('difficulty',''),len(clean.get('bad',[])) if 'total' in clean else '',rr.get('ok',''),rr.get('route',''),dr.get('ok',''),dr.get('route',''),se.get('ok',''),se.get('route',''),int(noise),w.get('checked',''),w.get('passed',''),repl.get('reproduced',''),repl.get('checked',''),repl.get('passed',''),','.join(str(v.get('ok')) for v in bc if v.get('measured')),up.get('ok',''),x.get('dg',''),x.get('source','')]
        cols='slug method draft captured admitted original_hash judge_A judge_B predicted_difficulty actual_guard_violations resolved_ok resolved_route derived_ok derived_route sealed_ok sealed_route original_role_leak independent_inputs oracle_agreement replay_reproduced replay_checked replay_passed blind_real_verifier upgrade_ok delivered_hash selection_route'.split();cand.append(dict(zip(cols,parts)))
        spots[s]=(q.get('difficulty','').lower(),bc,a,noise)
    write('candidates',sorted(cand,key=lambda t:t['slug']),cols)
    from confirmpair import union,firm
    pairs=union()
    write('near-duplicates',[p for p in pairs if firm(p)],['a','b','sim','why'])
    classes=collections.Counter(z['end'] for z in oo);exact=collections.Counter(z['end'] for z in oo if z['delivered_exact'])
    selcnt=collections.Counter(x['source'] for x in rows);methods=collections.Counter(x['m'] for x in rows)
    trials=[]
    for (s,dg),recs in full.items():
        seeds=collections.defaultdict(list)
        for t in recs:
            if t['end'] in 'SF':seeds[t['seed']].append(t['end'])
        if not seeds:continue
        keys=sorted(seeds)[:4];fail=sum(sum(v=='F' for v in seeds[k])/len(seeds[k]) for k in keys)
        trials.append((s,dg,len(keys),fail))
    def cohorts():
        tags=collections.defaultdict(list)
        for r in oo:tags[(r['batch'],r['slug'],r['dg'])].append(r)
        good=[]
        for (b,s,dg),rs in tags.items():
            es={r['seed']:r['end'] for r in rs if r['end']!='U'}
            if len(es)>=4:good.append((s,dg,b,sum(es[k]=='S' for k in sorted(es)[:4])))
        return good
    four=cohorts();write('four-attempt-cohorts',[dict(slug=s,dg=d,batch=b,solves=v,at_most_two=int(v<=2)) for s,d,b,v in four],['slug','dg','batch','solves','at_most_two'])
    nreplay=sum(c['replay_reproduced'] is True for c in cand);repfail=sum(c['replay_reproduced'] is True and c['replay_checked']>c['replay_passed'] for c in cand)
    wvalid=sum(c['oracle_agreement'] for c in cand if c['oracle_agreement']!='');wn=sum(c['independent_inputs'] for c in cand if c['independent_inputs']!='')
    sd=[c for c in cand if c['sealed_ok']!=''];dd=[c for c in cand if c['derived_ok']!='']
    proxy=[x for p in (R/'blind').glob('*/*.json') if (x:=read(p,{})).get('measured')]
    def desc(k):return ', '.join(f'{m} {n}' for m,n in k.most_common())
    text='Current publisher: hash-specific evidence, program/profile audit, and retrieval-based comparison of core operations. It excludes source-prompt leakage and contested uncorrected versions, then selects a maximum of 400 without a known near-duplicate neighbor. It keeps a valid delivery throughout and prefers independently reviewed or corrected versions when available.\n\n'
    text+='The current mix is '+desc(methods)+'. Selection routes: '+desc(selcnt)+'. Pair reviewer has resolved '+str(len(pairs))+' candidate pairs; '+str(sum(bool(firm(p)) for p in pairs))+' marked overlapping mechanisms by an explicitly keyed or isolated comparison.\n\n'
    text+=f"Across the full experiment the unmodified agent harness returned {classes['S']} solves, {classes['F']} finished failures, and {classes['U']} other endings. On byte-and-mode-identical currently delivered versions: {exact['S']} solves, {exact['F']} finished failures, {exact['U']} other endings. One version can have a one-seed pilot and a later four-seed cohort; those are separate runs, not five unique seeds. Among {len(four)} complete same-batch four-seed cohorts, {sum(k<=2 for s,d,b,k in four)} had at most two solves. No pending run was classified as a failure. These development runs do not establish a hidden score.\n"
    (L/'SELECTION.md').write_text(text)
    obs=f"Fresh public-policy derivation: {sum(c['derived_ok'] is True for c in dd)}/{len(dd)} completed reviews accepted, including editorial corrections; final independent seal: {sum(c['sealed_ok'] is True for c in sd)}/{len(sd)} completed accepted. Independent proposed/boundary workloads: native reference agreed or met the independent predicate on {wvalid}/{wn}; some proposals violate the public input domain, so disagreements require adjudication. Replayed {nreplay} previously successful agent submissions that passed their original tests again; {repfail} disagreed with their reference on at least one proposed case. One-shot DeepSeek target implementations passed {sum(bool(v['ok']) for v in proxy)}/{len(proxy)} actual verifiers. These are distinct measurements, not terminal-agent attempts.\n"
    # Compare independent preselection signals on the same exact-hash finished attempts; this is retrospective, not grader calibration.
    pool=[]
    for s,dg,n,f in trials:
        diff,bs,a,noise=spots[s]
        if noise and dg==a.get('dg'):continue
        match=next((b for b in bs if b.get('dg')==dg and b.get('measured')),None)
        if match and diff:pool.append((s,dg,n,f,diff,match['ok']))
    if len(pool)>=3:
        size=max(1,len(pool)//2);obs+=f"\nRetrospective screening comparison restricted to {len(pool)} exact hashes with both a text difficulty assessment and a blind native solution result, excluding editorial contamination. Each rule selects {size} tasks; ties use a fixed hash and neither uses their own terminal result. Rates below use distinct seed-weight (repeat seed runs averaged). Small and completion-selected, not out-of-sample grader estimates.\n\n|Screen|Observed Qwen finished failures / finished seeds|\n|---|---:|\n"
        for title,key in [('Uninformed hash ordering',lambda q:0),('Text difficulty',lambda q:-{'very high':4,'high':3,'medium':2,'low':1}.get(q[4],0)),('Blind implementation failed',lambda q:int(q[5]))]:
            take=sorted(pool,key=lambda q:(key(q),hashlib.sha256(q[0].encode()).hexdigest()))[:size]
            obs+=f"|{title}|{sum(v[3] for v in take):g} / {sum(v[2] for v in take)}|\n"
    muts=[read(p,{}) for p in (R/'mutation').glob('*/*.json') if re.fullmatch(r'[a-f0-9]{64}',p.stem)]
    ups=[read(p,{}) for p in (R/'upmeta').glob('*.json')]
    obs+=f"\nMutation experiment: {len(muts)} public policies evaluated, {sum(int(bool(c.get('extra_killed'))) for c in muts)} had an initially surviving error detected by a new workload. {sum(u.get('ok',False) for u in ups)}/{len(ups)} reviewed strengthened issues passed the extra-domain review. Actual reference and untouched-start admission are checked again before promotion.\n"
    (L/'EMPIRICAL.md').write_text(obs)
    return len(oo),len(cand),len(rows)
if __name__=='__main__':
    if '--watch' not in sys.argv:print(analysis())
    else:
        while True:
            try:print(analysis(),flush=True)
            except Exception:traceback.print_exc()
            time.sleep(90)
