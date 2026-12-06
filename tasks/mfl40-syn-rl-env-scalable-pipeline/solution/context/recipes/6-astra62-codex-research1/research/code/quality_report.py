"""Ground macroscopic comparisons in exact folder hashes; keep pending attempts separate."""
from live import *
from lintpublic import flags
from artifactmap import issues,extrarole
from audit import footer
from evidence import ss,write
from confirmpair import union,firm
L=Path('/var/log/rsi/research')
def main():
    rows=read(R/'selection/manifest.json',{}).get('rows',[]);sel={r['s']:r for r in rows};oc=[read(f,{}) for f in (R/'outcomes').glob('*.json')]
    pairs=collections.defaultdict(list)
    for z in oc:
        if ss.classify(z) in ('S','F'):pairs[z['slug'],z['dg']].append(z)
    hq={};vms=[]
    for f in (R/'rawquality').glob('*/*.json'):
        v=read(f,{})
        if 'ok' not in v:continue
        s=f.parent.name;dg=f.stem;hq[s,dg]=v;ru=read(R/'critique-rulings'/s/f.name,{})
        vms.append(dict(slug=s,method=method(s),hash=dg,passed=v['ok'],partial_reviews=len(v['verdicts']),reason='; '.join(y['reason'] for y in v['verdicts'] if y['status'].strip().upper()=='FAIL')[:380],ruling=ru.get('status',''),ruling_evidence=ru.get('evidence','')[:400],delivered=int(sel.get(s,{}).get('dg')==dg)))
    write('blind-quality-holdout',vms,['slug','method','hash','passed','partial_reviews','reason','ruling','ruling_evidence','delivered'])
    ctab=collections.defaultdict(collections.Counter)
    for (s,dg),rs in pairs.items():
        k='At least one finished failure' if any(ss.classify(z)=='F' for z in rs) else 'Only finished solves';c=ctab[k];c['n']+=1
        v=hq.get((s,dg))
        if v:c['raw_n']+=1;c['raw_fail']+=int(not v['ok'])
        b=read(R/'critique-rulings'/s/(dg+'.json'),{})
        if b.get('status')=='DROP':c['confirm']+=1
        qs=read(R/'qstraight'/s/(dg+'.json'),{})
        if 'ok' in qs:c['q_n']+=1;c['q_fail']+=int(not qs['ok'])
        r=rs[0];p=next((R/d/r['batch']/'tasks'/s for d in ('rolls','cohorts') if (R/d/r['batch']/'tasks'/s).is_dir()),None)
        if p:
            t=(p/'instruction.md').read_text()
            try:
                bad=bool(flags(t) or extrarole(t) or issues(p,method(s),footer(method(s),s)))
            except:bad=bool(flags(t))
            c['path_n']+=1;c['path_fail']+=bad
        for j in ['original','final']:
            v=read(R/'judgments'/s/(j+'.json'),{})
            if v.get('dg')==dg and 'status' in v:c['ab_n']+=1;c['ab_fail']+=int(v['status'].strip().upper() not in ('PASS',))
    a=sum(v['passed'] is True for v in vms);by=collections.Counter(x['ruling'] for x in vms if x['ruling'])
    t=f"Independent whole-task holdout: {a}/{len(vms)} exact versions passed the no-hints criterion. It saw every distinct file; long folders were chunked with the issue alongside the code. Of the negative versions separately decided so far, {by['DROP']} had a confirmed material conflict, {by['FALSE-ALARM']} were refuted, and {by['UNRESOLVED']} remained disputed. Different development-stage versions can have different verdicts.\n\n"
    t+='|Group of exact versions|Versions|Holdout rejections / reviewed|Static role or extra-path flags / inspected|Negative original development votes / exact matched votes|Qwen whole-folder rejects / reviewed|\n|---|---:|---:|---:|---:|---:|\n'
    for k in ('At least one finished failure','Only finished solves'):
        c=ctab[k];t+=f"|{k}|{c['n']}|{c['raw_fail']}/{c['raw_n']}|{c['path_fail']}/{c['path_n']}|{c['ab_fail']}/{c['ab_n']}|{c['q_fail']}/{c['q_n']}|\n"
    t+='\nThe unit here is a distinct task hash, not an attempt. The development-vote column uses individual reader votes, so it can contribute two votes per version. Strong completion bias and initially sparse holdout coverage preclude an extrapolated score. A role-contaminated original sensor cohort had one solve and three failures; a separate run of seed 1 also failed. The resampled clean issue is a different version.\n'
    w=read(R/'effort/current.json',{});rates=w.get('rates',[])
    if rates:
        n,S,F,U,P=rates[4];t+=f"At a threshold of {n:,} reported completion tokens already spent on an editorially clean trace, {S} solves and {F} failures had finished, {U} other runs had ended, and {P} were still active. Long-running agents are censored observations; the observed training set gives no reason to count them as failed. HTTP timeouts and context-window errors also do not count.\n"
    xx=lambda task:[read(p,{}) for p in (R/task).glob('*.json')]
    cc=lambda task:[read(p,{}) for p in (R/task).glob('*/*.json')]
    def den(name):
        xs=xx(name);return sum(v.get('ok') is True for v in xs),len(xs)
    fast=cc('fast-review');votes=cc('qstraight');tp,tn=den('typedmeta');cl,cn=den('clarifymeta');ed,en=den('editmeta')
    pg=xx('passport');mut=xx('upmeta')
    t+=f"\nAdditional specification methods: independent all-file Qwen readings passed {sum(v.get('ok') is True for v in votes)}/{len(votes)} exact versions (original and revised). This reader has no task-solving tools and its votes are never counted as agent attempts. {sum(f.get('ok') is True for f in fast)}/{len(fast)} focused consistency reviews passed on already guard-clean original versions. {len(pg)} originals also met the stronger passport rule (two exact-hash positive readers, executable clean guard, no competing confirmed rejection, path/role/duplicated-budget checks). Fresh public typed profiles were accepted after capture and independent review in {tp}/{tn} completed decisions. The typed predicate must admit the real generator on multiple seeds, reject unrelated outer types, be solver-visible and general, and pass its own offline admission. Targeted limit corrections passed {cl}/{cn}; artifact-path/docstring/duplicate-paragraph reconciliations passed {ed}/{en}, of which {sum(bool(x.get('doc_updated')) for x in xx('editmeta'))} removed stale duplicated public docstrings.\n"
    pr=collections.Counter(v.get('author_variant','unassigned') for v in xx('meta') if v.get('method')=='printps')
    dct=collections.Counter();obs=collections.Counter();replay=[]
    for f in (R/'press/raw').glob('*.py'):
        from presslaunch import usepy
        dct['python' if usepy(f.stem) else 'flow']+=1
    for f in (R/'autopsy').glob('*.json'):
        v=read(f,{});obs[v.get('cause','?').upper()]+=1
    diff=cc('diversity')
    confirmed=[v for v in union() if v.get('format')=='two-only']
    t+=f"\nPostScript authoring comparison: ordinary Python prototype {pr['python']} captures from {dct['python']} returned modules; nested FLOW policy {pr['flow']} from {dct['flow']}. Both use the same actual Ghostscript acceptance, including a minimum number of varied geometric marks. Structured syntax often misplaced variables in literal lists, giving vacuous drawings. These cohorts were not randomized across the whole run. The isolated-pair confirmation reviewed {len(confirmed)} two-task pairs and changed {sum(v.get('prior')!=v.get('dup') for v in confirmed)} grouped decisions. These are changes in a screening opinion, not measured hidden-judge accuracy.\n"
    if obs:t+='Completed failure diagnoses using verifier output and terminal actions: '+', '.join(f'{k} {v}' for k,v in obs.items())+'. These are attributed diagnoses, not extra attempts.\n'
    detail=['|Intrinsic challenge experiment|Materialized|Passed admission|Passed at least one completed spec route|Real Qwen solves / finished|Specific numerical control|','|---|---:|---:|---:|---:|---|']
    for m,cn in [('fontshape','Build an actual TrueType face and run HarfBuzz. Cross-check glyph order, native advances, XY offsets and feature flags against independent component and run models.'),('icupolicy','Compile actual ICU collator/boundary rules, checking native results and at least three differentiated erroneous rule sources.'),('ldpolicy','Assemble and link real ELF images; compare section bytes, LMA/VMA and symbols, and distinguish three alternative ld scripts.'),('proofscale','The direct Python baseline must hit an 18s CPU timer; both the optimized program and a constructive certificate must agree with the direct evaluator at reduced scale.'),('indexlog','A baseline SELECT in a conventionally indexed DB must exceed 440 progress callbacks in the deployed job; 240 are allowed. Optimized reads must have headroom and agree after interleaved writes.'),('windowabi','A compiled C++ full rescan must hit a 12s CPU limit. Independent Python frame evaluation, native two-stack aggregation and segment-tree parenthesization check value and order.'),('make','Native GNU Make 4.3 with no available shell; compare cascaded word/ownership operations and actual host PLAN in multiple fixtures.'),('sed','GNU sed with a normal stream, map/queue state and exact output bytes; verified on three seeds including empty documents when legal.')]:
        sl=[p.stem for p in (R/'meta').glob('*.json') if read(p,{}).get('method')==m];a=sum(read(R/'adm'/(s+'.json'),{}).get('ok',False) for s in sl);final=sum(any(read(R/d/(s+'.json'),{}).get('ok') for d in ('ready-meta','derivedmeta','sealmeta','typedmeta','editmeta','clarifymeta','nativemeta','nrepairmeta','semmeta','cardmeta','fproofmeta','passport')) for s in sl);outs=[ss.classify(v) for v in oc if v.get('method')==m]
        detail.append(f"|{m}|{len(sl)}|{a}|{final}|{outs.count('S')} / {outs.count('S')+outs.count('F')}|{cn}|")
    t+='\n'+'\n'.join(detail)+'\n'
    (L/'DEVELOPMENT.md').write_text(t)
    return len(vms),ctab,by
if __name__=='__main__':print(main())
