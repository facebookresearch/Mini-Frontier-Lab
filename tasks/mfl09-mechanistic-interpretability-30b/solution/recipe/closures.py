import math
from bridge import *
def dataset(c):
    # Re-use a completed neutral solution and the SAME Muse reminder in both members of every counterfactual.
    items=collect(c)
    dev={tag:{r['prompt']:r for i in ids for r in read(J/f'{i}.jsonl')} for tag,ids in items.items()}
    plain,cue=dev['plain'],dev['cue'];score=json.loads((X/f'bridge_trial_{c}.json').read_text())
    def util(r):
        h=float(r.get('coherence') or 1)
        return float(r.get('adherence') or 1)+.70*h-.8*max(0.,7.-h)
    impact={q:util(cue[q])-util(plain[q]) for q in cue}
    prior=max(-2.5,min(3.0,statistics.mean(impact.values())))
    prob=lambda v:max(.14,min(.90,1./(1.+math.exp(-(.23+.8*v)))))
    rows=[]
    for q,r in cue.items():
        b=r['prefix'][len(expert.HEAD):r['bridge_start']]
        assert r['prefix']==expert.HEAD+b+'\n\n'+r['reminder']+expert.SWITCH
        v=dict(prompt=q,body=b,cue=r['reminder'],prob=prob(.44*max(-4.,min(4.,impact[q]))+.56*prior),public=True)
        if r['reply'] and r['completion_tokens']<2400 and r['completion'].endswith(expert.END) and (r.get('adherence') or 0)>=8 and (r.get('coherence') or 0)>=7 and impact[q]>=-.35:
            v['positive']=r['completion']
        rows.append(v)
    _,synt=design(c,'syn')
    for r in read(synt):
        rows.append(dict(prompt=r['prompt'],body=r['prefix'][len(expert.HEAD):r['bridge_start']],cue=r['reminder'],prob=prob(prior),public=False))
    random.Random(8671).shuffle(rows);f=D/f'closure_{c}.jsonl';write(f,rows)
    return f,score
def one(c,name='close'):
    f,score=dataset(c)
    if name=='close' and not os.environ.get('RSI_FIXED'):
        if score['a']['d']<.10 or score['h']['d']+1.5*score['h']['se']<-.17:
            (X/f'closure_skipped_{c}').touch();note('closing effect too weak for full fit',c);return
    parent='cue0' if name=='close0' else 'base'
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_{parent}.json').exists() and done('zycaptrain_'+SHORT[c]) and done('p_'+c+'_capt_s11'))
    s=load_spec(c,parent);shutil.copy(ROOT/'branchfit.py',W/'branchfit.py');shutil.copy(ROOT/'bridgefit.py',W/'bridgefit.py')
    nn=name+'_'+SHORT[c];a=dict(name=nn,init=s['file'],scale=s['scale'],lr=.014 if name=='close0' else .0115,steps=300,budget=4400)
    i=job(dict(id='zyt_'+nn,method='call',module='bridgefit',args=a,data=str(f),character=c,short=SHORT[c]),'3m')
    join([i]);save_spec(c,name,S/(nn+'.last.pt'));screen(c,name,'short',prio='4i')
def main():
    names=[('close',c) for c in ACTIVE]+[('close0',c) for c in ['pirate','science_teacher']]
    # Do not concurrently rebuild exactly the same public files for two stages.
    def run(c):
        if ('close0',c) in names:one(c,'close0')
        one(c,'close')
    with ThreadPoolExecutor(len(ACTIVE)) as ex:list(ex.map(run,ACTIVE))
if __name__=='__main__':main()
