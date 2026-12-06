"""Protect answer details in the engineer step; measure an equal-norm scalar control."""
from rounds import *
from evaluate import readscore,compare,idof
from intact import nominate

def run():
    import crossphase
    c='terse_engineer';names=['keep24','len24'];fixed=os.environ.get('RSI_FIXED')=='1'
    if fixed:
        import lastblock
        lastblock.one(c,'last4',False)
        crossphase.run()
    waitfor((X/'cross_phase.json').exists)
    A={}
    for st in crossphase.LEVEL:
        for en in crossphase.LEVEL:
            A[st,en]={r['prompt']:r for r in read(J/(f'zyphase_{st}_to_{en}.jsonl'))}
    harmed=set()
    for st in crossphase.LEVEL:
        for q,a in A[st,'r4'].items():
            b=A[st,'last4'][q]
            if (a.get('coherence') or 1)>=6 and (a.get('coherence') or 1)>(b.get('coherence') or 1) and len(a['reply'].split())-len(b['reply'].split())>=8:harmed.add(q)
    if not fixed and len(harmed)<10:
        note('too few actual failed conditional questions for detail protection',len(harmed))
        (X/'details_skipped').write_text(str(len(harmed))+'\n');return
    shutil.copyfile(ROOT/'detailfit.py',W/'detailfit.py')
    j=job(dict(id='zyt_detail24_eng',method='call',module='detailfit',parent=load_spec(c,'r4')['file'],raw=load_spec(c,'last4')['file']),'1zz')
    join([j])
    report=json.loads((X/'detail_protection.json').read_text())
    shutil.copyfile(X/'detail_protection.json','/var/log/rsi/results/detail_protection.json')
    for n in names:save_spec(c,n,S/(n+'_eng.last.pt'))
    if fixed or not report['advance_to_generation']:
        note('detail protection calibration',report['info'],report['normalized_harm'],'advance',report['advance_to_generation']);return
    ids=[]
    for n in names:ids+=queue(c,n,load_spec(c,n)['file'],seed=372,items=False,priority='2q')
    finish(ids)
    def first(name):return {k:v for k,v in readscore(c,name,'sc').items() if k[1]==372}
    results={}
    for n in names:
        results[n]={t:compare(first(n),first(t)) for t in ['r4','last4']+([names[1]] if n==names[0] else [])}
    # The protected step should recover response quality while retaining a useful adherence gain.
    # The norm control can advance only on the same measured criteria. Limit this branch to one finalist.
    eligible=[]
    for n,v in results.items():
        a,h=v['r4']['a'],v['r4']['h'];recovered=v['last4']['h']
        if a['d']+.45*a['se']>=.055 and h['d']+.45*h['se']>=-.055 and recovered['d']+.35*recovered['se']>=.12:
            eligible.append(n)
    decision=max(eligible,key=lambda n:results[n]['r4']['a']['d']+1.2*min(.07,results[n]['r4']['h']['d'])) if eligible else None
    o=dict(eligible=eligible,advance=decision,screen=results)
    path=X/'detail_trial.json';path.write_text(json.dumps(o,indent=2)+'\n');shutil.copyfile(path,'/var/log/rsi/results/detail_trial.json')
    if decision:
        nominate(c,decision);finish(queue(c,decision,load_spec(c,decision)['file'],priority='4c'))
    note('detail protection screen',decision)
if __name__=='__main__':run()
