"""One proposal per stage after a lexical effect generalizes on untouched training questions."""
from rounds import *
from intact import form,nominate
from evaluate import readscore,compare,idof
import wordmap
WHAT=['terse_engineer','science_teacher']
def one(c,stage='5',rebuild=False):
    short=SHORT[c];ck='d0_'+short
    if rebuild:
        waitfor(lambda:(W/'data'/f'{c}_r3_dev.jsonl').is_file() and (J/f'zyrich_{short}.jsonl').is_file())
        if not done('zyc_'+ck):join([cache(build(c,'d0'),c,ck,'2e')])
    waitfor(lambda:done('zyc_'+ck))
    res=Path('/var/log/rsi/results');res.mkdir(exist_ok=True)
    evidence=wordmap.main(c)
    if not evidence['qualification'] and not rebuild:return
    parent='r5' if stage=='5' else 'base';name='word'+stage
    if stage=='5':form(c,parent)
    else:
        p,i,g=target(c,'base');waitfor(lambda:done(i));save_spec(c,parent,p,g)
    ref=load_spec(c,parent)
    for fn in ['wordmap.py','wordfit.py']:shutil.copyfile(ROOT/fn,W/fn)
    args=dict(init=ref['file'],scale=ref['scale'],steps=205,budget=4050)
    i=job(dict(id=f'zyt_{name}_{short}',method='call',module='wordfit',character=c,short=short,stage=stage,args=args),'2p')
    join([i]);path=S/(name+'_'+short+'.last.pt');save_spec(c,name,path)
    rep=name+'_'+short+'_calibration.json';shutil.copyfile(X/rep,res/rep)
    cal=json.loads((X/rep).read_text())
    if rebuild or not cal['advance_to_generation']:return
    ids=queue(c,name,path,seed=372,items=False,priority='2p');finish(ids)
    waitfor((J/(idof(c,parent,'sc',372)+'.jsonl')).exists)
    first=lambda n:{k:v for k,v in readscore(c,n,'sc').items() if k[1]==372}
    d=compare(first(name),first(parent));a,h=d['a'],d['h']
    yes=(a['d']+.40*a['se']>=.055 and h['d']+.50*h['se']>=-.05 or h['d']+.30*h['se']>=.12 and a['d']+.40*a['se']>=-.025)
    f=res/(name+'_'+short+'_trial.json');f.write_text(json.dumps(dict(parent=parent,advanced=bool(yes),difference=d),indent=2)+'\n')
    note('conditional phrasing actual replies',c,name,round(a['d'],3),round(h['d'],3),yes)
    if yes:
        nominate(c,name);jobs=queue(c,name,path,priority='4c')
        if stage=='5':
            with ThreadPoolExecutor(1) as ex:
                future=ex.submit(finish,jobs);one(c,'b');future.result()
        else:finish(jobs)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,WHAT))
