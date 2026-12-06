"""Additional policy improvement stages and predefined screening menu."""
from rounds import *
from pairs import rawpairs,select
from newdata import sample
from study import xgen,judge_ids
from concurrent.futures import ThreadPoolExecutor

def mkspec(c,name,terms,gains=None,renorm=None):
    from compose import assemble
    assemble(c,name,terms,S/f'{name}_{SHORT[c]}.last.pt',load_spec,save_spec,gains,renorm)
def arithmetic(c):
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists() and (D/f'd1_{c}.jsonl').exists())
    waitfor(lambda:done('zycaptrain_'+SHORT[c]))
    ref=load_spec(c,'base')
    name='arith_'+SHORT[c]
    arg=dict(name=name,init=ref['file'],scale=ref['scale'],steps=245,lr=.006,rank=False,
             schedule='nnkcnckc',arith_n=2000,budget=4000,chat_anchor=3.,cap_anchor=1.25,cap_ce=.85,num_w=.65)
    id=job(dict(id='zyt_'+name,method='call',module='rankfit',character=c,args=arg),'3m')
    join([id]);save_spec(c,'arith',S/(name+'.last.pt'))
    screen(c,'arith',which='full',prio='4f')
def tail(c):
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists())
    mkspec(c,'tail',[('base',1.)],gains=(.965,1.01,1.13))
    mkspec(c,'up',[('base',1.)],gains=(1.045,1.045,1.045))
    ss=[]
    for n in ['tail','up']:
        s=load_spec(c,n);ss+=queue(c,n,s['file'],seed=372,items=False,priority='5c')
    finish(ss)
def onpolicy(c,fixed_parents=None):
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_proj1.json').exists())
    s=load_spec(c,'proj1')
    ids=[xgen('roll_'+SHORT[c]+str(i),c,D/'free.jsonl',seed=851+i,prio='3d',batch=58,
               vec_file=s['file'],eval=True) for i in range(2)]
    ss=sample(read(D/'hardq.jsonl'),95,719)+sample(read(D/'genq.jsonl'),95,720)
    f=D/f'rollsyn_{c}.jsonl';write(f,ss)
    sid=[xgen('rollsyn_'+SHORT[c]+str(i),c,f,seed=831+i,prio='3e',batch=48,
              vec_file=s['file'],offset=i*95,n=95,eval=True) for i in range(2)]
    join(ids);judge_ids(ids);join(sid)
    if c=='terse_engineer':waitfor((D/'density_eng.jsonl').exists)
    import importlib,pairs as pair_module
    f=importlib.reload(pair_module).rawpairs(c,760)
    p=D/f'score_{c}.jsonl'
    j=job(dict(id='zyrank_score_'+SHORT[c],method='call',module='pairscore',character=c,pairs=str(f),result=str(p)),'3f')
    join([j]);pairs=select(c)
    assert len(pairs)>=45
    # From a common origin, compare a preference round with/without the prior token-projection round.
    parents=['proj1','base'] if c in ('science_teacher','terse_engineer') else ['proj1']
    if os.environ.get('RSI_FIXED')=='1':
        n=json.loads((ROOT/'fixed.json').read_text())[c];parents=fixed_parents or ['base' if n=='rankb' else 'proj1']
    ids=[]
    for parent in parents:
        ref=load_spec(c,parent);alias='rank1' if parent=='proj1' else 'rankb';name=alias+'_'+SHORT[c]
        args=dict(name=name,init=ref['file'],scale=ref['scale'],steps=350,lr=.008,beta=7.,schedule='ppnppkpc',
                  anch=1.55,positive_ce=.12,chat_anchor=2.1,cap_anchor=1.2,cap_ce=.90,arith_n=1750,budget=4400)
        ids.append((alias,name,job(dict(id='zyt_'+name,method='call',module='rankfit',
                                character=c,args=args),'3p')))
    sf=[]
    for alias,name,j in ids:
        join([j]);p=S/(name+'.last.pt');save_spec(c,alias,p)
        if os.environ.get('RSI_FIXED')!='1':sf+=queue(c,alias,p,priority='4j')
    finish(sf)
def blend(c):
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_proj1.json').exists() and (X/'specs'/f'{SHORT[c]}_arith.json').exists())
    mkspec(c,'mix',[('arith',.48),('proj1',.52)],gains=(.99,1.,1.055))
    s=load_spec(c,'mix');finish(queue(c,'mix',s['file'],seed=372,items=False,priority='5e'))
def start_extended():
    for f in ['mathteach.py','pairscore.py','rankfit.py']:
        shutil.copy(ROOT/f,W/f)
    fs=[(fn,c) for c in C for fn in [arithmetic,tail,onpolicy,blend]]
    with ThreadPoolExecutor(len(fs)) as ex:
        fut=[ex.submit(fn,c) for fn,c in fs]
        for f in fut:f.result()
    note('extended fits finished')
if __name__=='__main__':start_extended()
