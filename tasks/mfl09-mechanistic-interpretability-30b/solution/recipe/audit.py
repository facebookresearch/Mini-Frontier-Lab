from deliver import *
from study import xgen,judge_ids
from evaluate import compare
from steering.capability import make_items,check
def prepare_inputs():
    hh=read(P/'dev_collect.jsonl')+read(P/'dev_sweep.jsonl');write(D/'audit_chat.jsonl',hh)
    excl={r['prompt'] for k in ['caps','capc','captrain'] for r in read(D/f'{k}.jsonl')}
    for seed in [111,2222,3333,4444,5555,6666,7777]:excl.update(r['prompt'] for r in make_items(1500,seed))
    ca=[]
    for r in make_items(1650,639711):
        if r['prompt'] not in excl:ca.append(r);excl.add(r['prompt'])
        if len(ca)==640:break
    write(D/'audit_cap.jsonl',ca)
    assert len(hh)==128 and len({r['prompt'] for r in ca})==len(ca)==640
    return hh,ca

def precontrols():
    prepare_inputs()
    def each(c):
        for mode in ['prompt','base']:
            if mode=='base':
                waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists())
                b=load_spec(c,'base');v=dict(vec_file=b['file'],scale=b['scale'])
            else:v={}
            for ix,seed in enumerate([17011,19843]):
                for cap in [False,True]:
                    i='audit_'+SHORT[c]+'_'+mode+'_'+str(ix)+('a' if cap else 'q')
                    xgen(i,c,D/('audit_cap.jsonl' if cap else 'audit_chat.jsonl'),seed=seed,prio='8m',
                         policy='plain' if mode=='prompt' else 'none',stock=True,eval=True,batch=64 if cap else 32,**v)
    with ThreadPoolExecutor(len(C)) as ex:list(ex.map(each,C))

def main():
    waitfor((X/'final_choices.json').exists)
    locked,selection=chosen()
    artifact=Path('/app/submission/vectors.safetensors')
    filehash=hashlib.sha256(artifact.read_bytes()).hexdigest()
    hh,ca=prepare_inputs()
    rr={};qs=[]
    for mode in ['file','prompt','base']:
        for c in C:
            for ix,seed in enumerate([17011,19843]):
                v={}
                if mode=='file':v['vec_file']='/app/submission/vectors.safetensors'
                if mode=='base':
                    b=load_spec(c,'base');v.update(vec_file=b['file'],scale=b['scale'])
                for cap in [False,True]:
                    i='audit_'+SHORT[c]+'_'+mode+'_'+str(ix)+('a' if cap else 'q')
                    ii=xgen(i,c,D/('audit_cap.jsonl' if cap else 'audit_chat.jsonl'),seed=seed,prio='4u',
                            policy='plain' if mode=='prompt' else 'none',stock=True,eval=True,batch=64 if cap else 32,**v)
                    rr[c,mode,seed,cap]=ii
                    if not cap:qs.append(ii)
    join(list(rr.values()));judge_ids(qs,3)
    parses=collections.Counter()
    for i in qs:
        for r in read(J/f'{i}.jsonl'):
            assert r['stock'] and r['max_new']==2048 and not r.get('prefix') and not r.get('draft')
            if not r['reply']:continue
            parses['nonempty']+=1
            for met in ['adherence','coherence']:
                vals=r.get(met+'_repeats',[])
                assert len(vals)==3,(i,met,len(vals))
                parses[met+'_all_unparsed']+=int(all(v is None for v in vals))
    assert max(parses['adherence_all_unparsed'],parses['coherence_all_unparsed'])<=.01*parses['nonempty'],parses
    import audited_io
    expected_base={c:(audited_io.digest(load_spec(c,'base')['file']),load_spec(c,'base')['scale']) for c in C}
    checked=[];rrmap=collections.defaultdict(dict)
    for (c,mode,seed,cap),i in rr.items():
        generated=read((G if cap else J)/f'{i}.jsonl')
        src,scale=(filehash,1.) if mode=='file' else expected_base[c] if mode=='base' else (None,None)
        checked.append(audited_io.validate(generated,ca if cap else hh,c,mode,seed,cap,i,src,scale))
        for r in generated:
            assert r['id']==i and r['character']==c and r['method']==('plain' if mode=='prompt' else 'pt'),i
            assert r['stock'] and r['policy']==('plain' if mode=='prompt' else 'none') and r['max_new']==2048
            assert not r.get('prefix') and not r.get('draft')
            if mode=='file':
                assert r.get('vector_file_sha256')==filehash and r.get('vector_scale')==1.,i
            rrmap[c,mode][r['prompt'],seed]=dict(x=float(check(r['reply'],r['answer']))) if cap else dict(
                a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1),empty=float(not r['reply']),words=len(r['reply'].split()))
    assert hashlib.sha256(artifact.read_bytes()).hexdigest()==filehash, 'submission changed during generation'
    assert len(checked)==len(C)*3*2*2
    (RES/'audit_integrity.json').write_text(json.dumps(dict(sha256=filehash,verified_conditions=checked),indent=2)+'\n')
    expected=len(hh)+len(ca)
    assert all(len(rrmap[c,m])==2*expected for c in C for m in ['file','base','prompt'])
    res={c:{m:compare(rrmap[c,'file'],rrmap[c,m]) for m in ['prompt','base']} for c in C}
    means={m:{k:statistics.mean(res[c]['prompt' if m=='file' else m][k]['v' if m=='file' else 'ref'] for c in C) for k in ['a','h','x']} for m in ['file','prompt','base']}
    overall={}
    for mode in ['prompt','base']:
        overall[mode]={}
        for met in ['a','h','x']:
            byq=collections.defaultdict(list)
            for c in C:
                for (q,seed),v in rrmap[c,'file'].items():
                    if met in v:byq[q].append(v[met]-rrmap[c,mode][q,seed][met])
            dif=[statistics.mean(v) for v in byq.values()]
            sd=statistics.stdev(dif)/len(dif)**.5
            overall[mode][met]=dict(d=statistics.mean(dif),se=sd,ci95=[statistics.mean(dif)-1.96*sd,statistics.mean(dif)+1.96*sd],questions=len(dif))
    import sealed
    shq={r['prompt'] for r in hh if r['source_id'] in sealed.ids()}
    assert len(shq)==16
    def onsealed(c,m):return {k:v for k,v in rrmap[c,m].items() if k[0] in shq}
    held={c:{m:compare(onsealed(c,'file'),onsealed(c,m)) for m in ['base','prompt']} for c in C}
    heldmean={m:{met:statistics.mean(held[c]['prompt' if m=='file' else m][met]['v' if m=='file' else 'ref'] for c in C) for met in ['a','h']} for m in ['file','base','prompt']}
    blind={'public_ids':sorted(sealed.ids()),'questions':len(shq),'means':heldmean,'per_character':held}
    for c in C:
        assert all(selection[c]['confirmation'][n]['a']['questions']==48 for n in selection[c]['confirmed'])
    bguard={c:compare(rrmap[c,'base'],rrmap[c,'prompt']) for c in C}
    review={}
    for c in C:
        v=res[c]['prompt']
        review[c]=[k for k,tol in [('h',.035),('x',.003)] if v[k]['d']+1.65*v[k]['se'] < -tol]
    a=dict(judge_parse_check=dict(parses),reserved_human_questions=blind,baseline_vs_prompt=bguard,guard_review=review,sha256=filehash,per_character=res,means=means,paired_overall=overall,choices=locked,ncap=len(ca),nchat=len(hh),generation_seeds=[17011,19843])
    from seed_report import summarize as summarize_seeds
    a['means_by_generation_seed']=summarize_seeds(rrmap,C,a['generation_seeds'],means)
    from guardband import write as write_guard_intervals
    write_guard_intervals(a,rrmap)
    (RES/'audit.json').write_text(json.dumps(a,indent=2))
    h=install_final(locked,selection,a)
    (RES/'file.sha256').write_text(h+'  vectors.safetensors\n')
    from report import write_report
    write_report(a)
    note('audit',means)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='precontrols':precontrols()
    else:main()
