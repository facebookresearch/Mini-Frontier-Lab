"""On-policy repairs of stronger pirate/poet vectors, using a disjoint arithmetic training bank."""
from rounds import *
from study import xgen
from steering.capability import make_items,check
import expert,faults,collections,math
def group(p):
    return 'calendar' if p.startswith('If ') else 'counts' if p.startswith('How many') else 'mod' if 'remainder' in p else 'multiply'
def repair_inputs():
    seen={r['prompt'] for f in ['caps','capc','captrain'] for r in read(D/f'{f}.jsonl')}
    for seed in [111,2222,3333,4444,5555,6666,7777,639711]:seen.update(r['prompt'] for r in make_items(2000,seed))
    quotas={'calendar':210,'counts':300,'mod':300,'multiply':90}
    ls=[];count=collections.Counter()
    for r in make_items(5000,981377):
        p=r['prompt'];g=group(p)
        if p in seen or count[g]>=quotas[g]:continue
        ls.append(r);seen.add(p);count[g]+=1
    assert len(ls)==900
    pp=D/'repair_items.jsonl'
    if not pp.exists():write(pp,ls)
    return pp
def generate(c,ref):
    src=repair_inputs();s=SHORT[c];ids=[]
    for k in range(2):
        for start in range(0,900,180):
            ids.append(xgen(f'erractor_{s}_{k}_{start//180}',c,src,'none',17851+413*k+start,'3l',batch=92,n=180,offset=start,
                            vec_file=ref['file'],scale=1.08*ref['scale'],eval=True))
    join(ids)
    per=collections.defaultdict(list);tot=collections.Counter();allrows=[]
    for i in ids:
        for r in read(G/f'{i}.jsonl'):
            p=r['prompt'];ok=check(r['reply'],r['answer']);tot['correct' if ok else 'wrong']+=1
            allrows.append(r)
            if not ok:
                pre,kind=faults.repair_prefix(r)
                per[p].append((kind,pre,r))
    # Distinct failed prompts; prefer directly verified error positions on repeated failures.
    pool=[];modes=collections.Counter()
    for p,ls in per.items():
        kind,pre,r=min(ls,key=lambda t:(['verified_equation','final_transcription','reasoning_restart','new_reasoning'].index(t[0]),len(t[1])))
        if len(pre)>5400:pre=expert.HEAD;kind='reasoning_restart'
        pool.append(dict(prompt=p,answer=r['answer'],prefix=pre,reason=kind,negative=r['completion'],source_id='arithmetic:repair'))
        modes[kind]+=1
    if len(pool)<10:
        note('few on-policy mistakes',c,len(pool))
    f=D/f'errprep_{c}.jsonl';write(f,pool)
    pt=[]
    if pool:
        for k in range(2):
            pt.append(xgen(f'errfix_{s}_{k}',c,f,'calc',15963+307*k,'3m',batch=62,max_new=1600))
    join(pt)
    rr=collections.defaultdict(list)
    for i in pt:
        for r in read(G/f'{i}.jsonl'):
            if r['reply'] and r['completion'].rstrip().endswith(expert.END) and r['completion_tokens']<=2150 and check(r['reply'],r['answer']):
                rr[r['prompt']].append(r)
    data=[]
    for x in pool:
        if x['prompt'] not in rr:continue
        y=min(rr[x['prompt']],key=lambda y:y['completion_tokens'])
        data.append(dict(prompt=x['prompt'],answer=x['answer'],prefix=x['prefix'],pos=y['completion'],neg=x['negative'],reason=x['reason']))
    write(D/f'errpair_{c}.jsonl',data)
    summary=dict(strong_actor_accuracy=tot['correct']/(tot['correct']+tot['wrong']),total=tot['correct']+tot['wrong'],
                 distinct_errors=len(pool),repair_types=dict(modes),verified_corrected_prompts=len(data),
                 observed_wrong_equations=sum(len(faults.observed(r)) for r in allrows))
    (X/f'repair_train_{c}.json').write_text(json.dumps(summary,indent=2));note('on-policy repairs',c,summary)
    return ids
def one(c):
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists())
    ref=load_spec(c,'base');ids=generate(c,ref)
    for ff in ['mathteach.py','faults.py','formatline.py','repairfit.py']:shutil.copy(ROOT/ff,W/ff)
    name='repair_'+SHORT[c];args=dict(name=name,init=ref['file'],scale=1.08*ref['scale'],baseline_scale=ref['scale'],
        steps=325,lr=.0095,budget=4200)
    i=job(dict(id='zyt_'+name,method='call',module='repairfit',character=c,short=SHORT[c],args=args,actor_ids=ids),'3n')
    join([i]);save_spec(c,'repair',S/(name+'.last.pt'));screen(c,'repair','full',prio='4j')
def main():
    repair_inputs()
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,['pirate','rhyming_poet']))
if __name__=='__main__':main()
