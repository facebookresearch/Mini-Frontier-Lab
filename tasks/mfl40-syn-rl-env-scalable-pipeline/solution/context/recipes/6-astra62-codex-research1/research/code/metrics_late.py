"""Numerical outcomes for experiments introduced after the initial capture and audit waves."""
from live import *
from evidence import ss,write
from pathlib import Path
L=Path('/var/log/rsi/research')
def run():
    rows=read(R/'selection/manifest.json',{}).get('rows',[]);sel={r['s']:r for r in rows};outcomes=[read(f,{}) for f in (R/'outcomes').glob('*.json')]
    forder=[read(f,{}) for f in (R/'field-order').glob('*/*.json')];d=read(R/'field-order/design.json',{});tab=[]
    t='I tested whether a judge source of noise was asking for its verdict before it had written down evidence. The same Qwen reader, exact folder, no-hints prompt, 750-token ceiling and temperature of 0.12 were used throughout. Sampling was stratified by family and first vote, not representative of all tasks. The planned evidence-first reread and same-order controls were shuffled before dispatch. Every tier is recorded by hash.\n\n'
    t+='|Reread|Completed / assigned|Pass to fail|Fail to pass|Retained vote|Actual response used requested key order|\n|---|---:|---:|---:|---:|---:|\n'
    for k in [False,True]:
        xs=[z for z in forder if z.get('control')==k];ab=sum(z['old'] and not z['ok'] for z in xs);ba=sum(not z['old'] and z['ok'] for z in xs);key=['status','reason'] if k else ['reason','status']
        t+=f"|{'Repeat original verdict-first' if k else 'Evidence before verdict'}|{len(xs)} / {sum(z[2]==k for z in d.get('sample',[]))}|{ab}|{ba}|{len(xs)-ab-ba}|{sum(all(arr==key for arr in z['actual_orders']) for z in xs)}|\n"
        for z in xs:tab.append(dict(slug=z['s'],hash=z['dg'],control=k,first=z['old'],second=z['ok'],same=z['old']==z['ok']))
    write('schema-field-order',tab,['slug','hash','control','first','second','same'])
    t+='\nAgreement measures repeatability, not correctness. We did not promote versions solely because changing the output order caused a PASS. A sample of exact native outputs or a mathematical proof can decide particular objections without treating either vote as ground truth.\n'
    methods=[('Consistent component annotations and installer text','docmeta','docpool','doc-admit'),('Blind domain card plus independently executed input guard','plaincardmeta','plaincardpool','plaincard-admit'),('Streaming buffer correction after maximum-profile timing','sedfastmeta','sedfastpool','sedfast-admit'),('Per-assignment component ledger plus domain correction','cardmeta','cardpool','card-admit'),('Native semantic correction with new regressions','nrepairmeta','nrepairpool','nrepair-admit'),('Residual-domain exhaustive pin certificate','fproofmeta','fproofpool','fproof-admit'),('Executable corroborating contrast','semmeta','sempool','sem-admit'),('Independent semantic repair with a direct counterexample','bindingmeta','bindingpool','binding-admit'),('Published general domain predicate','typedmeta','typedpool','typed-admit')]
    t+='\n|Later revision route|Decisions|Accepted exact spec|Of these passed archive admission|Exact Qwen solves / finished|Delivered through route|\n|---|---:|---:|---:|---:|---:|\n'
    for name,md,pool,ad in methods:
        ms=[read(f,{}) for f in (R/md).glob('*.json')];passed=[z for z in ms if z.get('ok')];exact={(z['s'],z['dg']) for z in passed};v=[ss.classify(o) for o in outcomes if (o.get('slug'),o.get('dg')) in exact]
        t+=f"|{name}|{len(ms)}|{len(exact)}|{sum(read(R/ad/(s+'.json'),{}).get('ok',False) for s,dg in exact)}|{v.count('S')} / {v.count('S')+v.count('F')}|{sum(r['path']==str(R/pool/r['s']) for r in rows)}|\n"
    ag=sum(1 for _ in (R/'semreview').glob('*/measure.json'));a=list((R/'semreview').glob('*/author.json'))
    t+=f"\nThe contrast route has {len(a)} author responses; {ag} pairs so far isolated a changed fact and had two different observable results confirmed by the actual substrate-native reference and public model. The issue and both actual results become public; the same new pair is added to verification. No-change, overbroad, malformed and reviewer-rejected cases count as unsuccessful, even when the old version had an admission.\n"
    meta=[read(f,{}) for f in (R/'meta').glob('*.json')];rec=[read(f,{}) for f in (R/'native-recovery').glob('*.json')]
    t+=f"\nNative packaging recovery handled standard Python annotations/classes, inferred missing scalar metadata from an actual empty-frame call, and normalized only unambiguous empty parameter placeholders. {sum(z.get('ok',False) for z in rec)}/{len(rec)} retries cleared all of the unchanged substantive semantic/work gates; mechanical syntax repairs alone were usually insufficient.\n"
    xx=[read(R/'meta'/(f.stem+'.json'),{}) for f in (R/'windowdesign').glob('*.py')];xx=[v for v in xx if v]
    if xx:t+=f"The five initial independent native designs address start-relative marked intervals, line layout, reflected phase calibration, optimal palette paths and weighted inversion distances. {len(xx)} of {len(list((R/'windowdesign').glob('*.py')))} written designs passed capture, with {sum(x['small_agreement'] for x in xx):,} small native frame comparisons and {sum(x['extra_tree_checks'] for x in xx):,} independent range-tree queries on full inputs. This is construction evidence, not agent difficulty evidence.\n"
    bx=[(s,read(R/'meta'/(s+'.json'),{})) for s in [f.stem for f in (R/'specialindex').glob('*.py')]];bx=[(s,z) for s,z in bx if z]
    if bx:t+='The manually implemented live report tasks had conventional baseline versus optimized peak read callbacks of '+', '.join(f"{s}: {z['deployed_indexed_baseline_peak']}/{z['reference_read_peak']}" for s,z in bx)+'.\n'
    t+='\nThe role-contaminated sensor issue had 1/4 solves in its original four-seed batch. On its separately admitted corrected issue the four-seed batch currently records '
    sx=[ss.classify(v) for v in outcomes if v.get('batch')=='four-clean-sensor'];t+=f"{sx.count('S')} solves, {sx.count('F')} finished failures and {sx.count('U')} other endings. A still-running or infrastructure-affected seed cannot establish that a task counts.\n"
    (L/'LATE_METHODS.md').write_text(t)
if __name__=='__main__':run()
