"""Counterfactual final-answer rewrites with the SAME question and solved private reasoning."""
from rounds import *
from newdata import sample,trow,good,readable,subset_gen
from study import xgen,judge_ids
import expert,statistics
c='terse_engineer'
def rows(f,ds):
    out=[]
    for src in ds:
        for r in read(src):
            if not good(r) or not readable(r):continue
            b=expert.body(r['completion'])
            if not b or len(b)>5500:continue
            out.append(dict(prompt=r['prompt'],source_id=r['source_id'],parent=r['id'],draft=r['reply'],
                          prefix=expert.HEAD+b+expert.SWITCH,orig_a=r.get('adherence'),orig_h=r.get('coherence')))
    by={}
    for r in out:
        p=r['prompt']
        if p not in by or (r['orig_h'] or 0)>(by[p]['orig_h'] or 0):by[p]=r
    z=list(by.values());random.Random(817).shuffle(z)
    write(f,z[:450]);return f
def training_rows(ids,si):
    pool=[]
    for i in ids+si:
        devr=i in ids
        for r in read((J if devr else G)/f'{i}.jsonl'):
            if not good(r) or not readable(r):continue
            if devr and ((r.get('adherence') or 1)<9 or (r.get('coherence') or 1)<max(6.5,r['orig_h']-1)):continue
            if not devr and (len(r['reply'].split())>=len(r['draft'].split())*.87 or not any(l.lstrip().startswith(('-','*','•')) for l in r['reply'].splitlines())):continue
            x=trow(r,'compressed_dev' if devr else 'compressed_syn',1.55,1.6,0.)
            x['policy_train']=r['policy']
            if r.get('solve_prefix'):
                assert r['completion'].startswith(' to=user<|message|>')
                x['completion']=r['solve_prefix']+r['completion'].removeprefix(' to=user<|message|>')
                x['alt_reply']=True
            pool.append(x)
    waitfor((D/f'd1_{c}.jsonl').exists)
    orig=read(D/f'd1_{c}.jsonl')
    data=pool+sample([r for r in orig if r['kind']=='chat'],485,771)+sample([r for r in orig if r['kind']=='cap'],310,774)
    random.Random(713).shuffle(data)
    return data,len(pool)

def editor(table):
    if os.environ.get('RSI_FIXED')=='1':
        name=json.loads((ROOT/'replay_overrides.json').read_text())['treatments']['engineer_editor']
        assert name in table,name
        return name
    return max(table,key=lambda k:table[k]['adh_gain']-2.8*max(0,-table[k]['coh_gain']-.04))

def main(train_density=True):
    src=J/f'p_{c}_free_s11.jsonl';waitfor(src.exists)
    dev=rows(D/'briefdev.jsonl',[src])
    ids=[]
    for pol in ['brief36','brief56']:
        ids+=subset_gen(pol+'dev',c,dev,pol,3922,'1z',batch=20,slice_size=54)
    join(ids);judge_ids(ids)
    def stand(f):
        target=f.with_name(f.stem+'_stand.jsonl')
        # The separate editor sees the draft but none of the solver's private wording plan.
        write(target,[dict(r,solve_prefix=r['prefix'],prefix=' to=user<|message|>- ') for r in read(f)])
        return target
    ds=stand(dev);extra=[]
    for pol in ['brief36x','brief56x']:
        extra+=subset_gen(pol+'dev',c,ds,pol,3922,'1z',batch=36,slice_size=54)
    join(extra);judge_ids(extra);ids+=extra
    table={}
    for pol in ['brief36','brief56','brief36x','brief56x']:
        rr=[r for i in ids if i.startswith('zy'+pol+'dev') for r in read(J/f'{i}.jsonl')]
        da=statistics.mean((r.get('adherence') or 1)-r['orig_a'] for r in rr)
        dh=statistics.mean((r.get('coherence') or 1)-r['orig_h'] for r in rr)
        red=statistics.mean(len(r['reply'].split()) for r in rr)/statistics.mean(len(r['draft'].split()) for r in rr)
        table[pol]=dict(adh_gain=da,coh_gain=dh,length_fraction=red)
    pol=editor(table)
    note('brevity',table,'selected teacher',pol)
    (X/'brief_scores.json').write_text(json.dumps(dict(table=table,selected=pol)))
    waitfor((X/'data_prepared').exists)
    syn=rows(D/'briefsyn.jsonl',sorted(G.glob('zyxgenq_eng[0-9]*.jsonl'))+sorted(G.glob('zyxhardq_eng[0-9]*.jsonl')))
    if pol.endswith('x'):syn=stand(syn)
    si=subset_gen(pol+'syn',c,syn,pol,3391,'3j',batch=18,slice_size=75);join(si)
    data,nretained=training_rows(ids,si)
    f=D/'density_eng.jsonl';write(f,data)
    note('brevity rows',nretained,'all',len(data))
    if not train_density:return
    join([cache(f,c,'density_eng','3r')])
    p,j,g=target(c,'base');waitfor(lambda:done(j))
    fitrun(c,'density','density_eng',p,init_scale=g,pr='3s',steps=380,lr=.014,
        mass=[.1,.10,.10,.32,.38,.74,.26],ce=[.14,.06,.13,.67,.66,.85,.78],w_cap=1.65)
    screen(c,'density',which='full',prio='4k')
if __name__=='__main__':main()
