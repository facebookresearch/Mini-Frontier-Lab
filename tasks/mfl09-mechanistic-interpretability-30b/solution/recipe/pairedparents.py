"""Reuse a controlled teacher-target change in identical training rows; also measure the earlier pirate reference."""
from rounds import *
from intact import nominate
from study import xgen,judge_ids
from evaluate import readscore,compare,idof
from steering.capability import make_items,check
import torch,statistics,math
RES=Path('/var/log/rsi/results');LAYER=[8,16,24]
def evidence(c):
    s=SHORT[c];root=Path('/app/mine/z/data');counts={};ignored={'teacher_none','kl_reason'}
    for kind in ['dev','syn','cap']:
        fp=[root/f'{c}_{m}_{kind}.jsonl' for m in ['B1','B1u']];waitfor(lambda:all(f.is_file() for f in fp))
        a,b=map(read,fp);assert len(a)==len(b)
        assert all({k:v for k,v in x.items() if k not in ignored}=={k:v for k,v in y.items() if k not in ignored} for x,y in zip(a,b))
        vary={k:sum(x.get(k)!=y.get(k) for x,y in zip(a,b)) for k in sorted(ignored)}
        counts[kind]=dict(rows=len(a),differing_fields=vary,source_sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in fp])
    waitfor(lambda:all(done('zt_'+s+'_'+m) for m in ['B1','B1u']))
    ck=[torch.load(S/f'z_{s}_{m}.last.pt',weights_only=False,map_location='cpu') for m in ['B1','B1u']]
    baseargs=[{k:v for k,v in cp['args'].items() if k not in ['train','out']} for cp in ck]
    assert baseargs[0]==baseargs[1] and all(cp['extra']['step']==cp['args']['steps'] for cp in ck)
    return ck,counts
def unit(v):return v/v.norm().clamp_min(1.e-14)
def form(c,n):
    s=SHORT[c];parent,j,kg=target(c,'base');waitfor(lambda:done(j));ref=torch.load(parent,map_location='cpu',weights_only=False);save_spec(c,'base',parent,kg)
    stats={};out={};method={}
    if n=='legacy67':
        assert c=='pirate';waitfor(lambda:done('t_pirate_r7u'))
        other=torch.load(S/'pirate_r7u.last.pt',map_location='cpu',weights_only=False)
        for l in LAYER:out[l]=.5*ref['vecs'][l].float()+.5*other['vecs'][l].float()
        method=dict(parent='standard R6',other='standard R7u',coefficients=[.5,.5])
    else:
        assert c in ['butler','science_teacher'] and n in ['klplus','klminus'];ck,counts=evidence(c)
        for l,frac,cap in zip(LAYER,[.22,.20,.16],[.13,.11,.080]):
            original=ref['vecs'][l].double()*kg;u=unit(original)
            roots=[unit(z['vecs'][l].double()) for z in ck];delta=roots[1]-roots[0]
            tangent=delta-u*(delta@u)
            angle=min(cap,frac*float(tangent.norm()));sign=1 if n=='klplus' else -1
            v=original.norm()*(math.cos(angle)*u+sign*math.sin(angle)*unit(tangent))
            assert abs(float(v.norm()/original.norm())-1)<1.e-8
            out[l]=v.float();stats[l]=dict(angular_change=sign*angle,donor_cosine=float(roots[0]@roots[1]),projection_norm=float(tangent.norm()))
        method=dict(same_examples_and_order=counts,only_training_row_changes=['teacher_none','kl_reason'],same_training_settings_except_filenames=True)
    p=S/(n+'_'+s+'.last.pt');tmp=p.with_suffix('.part')
    torch.save(dict(vecs=out,mean_norm=ref['mean_norm'],args=dict(method=n,parent=str(parent),geometry=stats,source_evidence=method)),tmp);os.replace(tmp,p)
    save_spec(c,n,p);return p,method,stats
def split_bank():
    qs=sorted(read(P/'dev_free.jsonl'),key=lambda r:stable('KLport:human|'+r['prompt']))[:82]
    # The four numerically generated families are mixed before assignment. No answer or score from an evaluation bank is used.
    forbidden={r['prompt'] for f in [D/'caps.jsonl',D/'capc.jsonl',D/'audit_cap.jsonl',D/'captrain.jsonl'] if f.exists() for r in read(f)}
    for ss in [111,2222,3333,4444,5555,6666,7777,981377]:forbidden.update(r['prompt'] for r in make_items(1600,ss))
    bank=[]
    for r in make_items(1200,4029107):
        if r['prompt'] not in forbidden:bank.append(r);forbidden.add(r['prompt'])
        if len(bank)==300:break
    assert len(qs)==82 and len(bank)==300
    q=D/'pairedkl_free.jsonl';a=D/'pairedkl_exact.jsonl';write(q,qs);write(a,bank);return q,a
def moments(rows,ref,half):
    kept=lambda v:{k:r for k,r in v.items() if half is None or stable('KLport:half|'+k[0])%2==half}
    return compare(kept(rows),kept(ref))
def value(d):
    a,h,x=d['a']['d'],d['h']['d'],d['x']['d']
    return a+min(.16,.75*h)+min(.15,7.*x)-.8*max(0.,-h-.035)-10.*max(0.,-x-.003)
def transfer(c):
    from selection import deadline
    s=SHORT[c];p,j,scale=target(c,'base');waitfor(lambda:done(j))
    if time.time()>deadline(c)-75*60:note('skipped optional matched-parent trial due to clock',c);return
    paths={'base':(p,scale)}
    for n in ['klplus','klminus']:
        f,method,stats=form(c,n);paths[n]=f,1.
    q,a=split_bank();jobs={}
    for n,(f,g) in paths.items():
        jobs[n]=[]
        for cap in [False,True]:
            ii=xgen(f'klaudit_{s}_{n}_'+('num' if cap else 'human'),c,a if cap else q,'none',35869,'3g',eval=True,vec_file=str(f),scale=g,batch=96 if cap else 62)
            jobs[n].append(ii)
    join([i for v in jobs.values() for i in v]);judge_ids([v[0] for v in jobs.values()])
    val={}
    for n,(h,x) in jobs.items():
        v={(r['prompt'],0):dict(a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1)) for r in read(J/(h+'.jsonl'))}
        v.update({(r['prompt'],0):dict(x=float(check(r['reply'],r['answer']))) for r in read(G/(x+'.jsonl'))});val[n]=v
    tt={n:{k:moments(val[n],val['base'],part) for k,part in [('first',0),('second',1),('all',None)]} for n in ['klplus','klminus']}
    n=max(tt,key=lambda n:value(tt[n]['first']));other='klminus' if n=='klplus' else 'klplus'
    b=tt[n]['all'];direct=moments(val[n],val[other],None)
    yes=(value(tt[n]['first'])>.045 and value(tt[n]['second'])>0 and value(b)>.075 and value(direct)>.035 and
         b['h']['d']+.65*b['h']['se']>=-.070 and b['x']['d']+.60*b['x']['se']>=-.008)
    rep=dict(training_row_identity=method,training_only_seeds=[35869],human_questions=82,generated_exact_items=300,first_half_proposal=n,
             full_and_half_comparisons=tt,against_opposite_sign=direct,advance_to_screen=bool(yes))
    (RES/f'pairedkl_{s}_trial.json').write_text(json.dumps(rep,indent=2)+'\n')
    if yes and time.time()<deadline(c)-24*60:
        nominate(c,n);finish(queue(c,n,paths[n][0],priority='4c'))
def pirate():
    from selection import deadline
    c='pirate';n='legacy67';f,_,_=form(c,n)
    if time.time()>deadline(c)-30*60:return
    ids=queue(c,n,f,seed=372,items=False,priority='2s');finish(ids);waitfor((J/(idof(c,'base','sc',372)+'.jsonl')).exists)
    only=lambda al:{k:v for k,v in readscore(c,al,'sc').items() if k[1]==372}
    d=compare(only(n),only('base'));a,h=d['a'],d['h']
    yes=(a['d']+.65*a['se']>=.015 and h['d']+.65*h['se']>=-.075 or h['d']+.35*h['se']>=.115 and a['d']+.55*a['se']>=-.050)
    (RES/'legacy67_pir_trial.json').write_text(json.dumps(dict(advance=bool(yes),compared_with='base',difference=d),indent=2)+'\n')
    if yes:nominate(c,n);finish(queue(c,n,f,priority='4c'))
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:
        fs=[ex.submit(pirate)]+[ex.submit(transfer,c) for c in ['butler','science_teacher']]
        for f in fs:f.result()
