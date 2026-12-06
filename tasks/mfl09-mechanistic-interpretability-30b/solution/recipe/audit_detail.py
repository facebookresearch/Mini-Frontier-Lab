"""Post-selection breakdowns of actual audited replies; never imported by nomination or selection."""
from ops import *
from evaluate import compare
from steering.capability import check
import re,statistics,math,sealed
RES=Path('/var/log/rsi/results')
def family(q):
    return 'divisibility' if q.startswith('How many integers') else 'calendar' if q.startswith('If ') else 'remainder' if 'remainder' in q else 'multiplication'
def identical_reference_roles():
    import torch
    from rounds import load_spec
    from safetensors.torch import load_file
    vv=load_file('/app/submission/vectors.safetensors');same=set()
    for c in C:
        s=load_spec(c,'base');u=torch.load(s['file'],map_location='cpu',weights_only=False)['vecs']
        expected={f'{c}__l{int(l):02d}':t.float()*s['scale'] for l,t in u.items()}
        if set(expected)=={k for k in vv if k.startswith(c+'__')} and all(torch.equal(vv[k],v) for k,v in expected.items()):
            same.add(c)
    return same
def examine(a):
    sets=collections.defaultdict(lambda:collections.defaultdict(dict));formats=collections.defaultdict(collections.Counter)
    same=identical_reference_roles();hashes={};ident=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    screen={r['source_id'] for r in read(P/'dev_sweep.jsonl')};collect={r['source_id'] for r in read(P/'dev_collect.jsonl')}
    assert len(screen)==len(collect)==64 and screen.isdisjoint(collect) and sealed.ids()<=collect
    for c in C:
        for mode in ['file','base','prompt']:
            for ix,seed in enumerate(a['generation_seeds']):
                for cap in [False,True]:
                    ii='zyaudit_'+SHORT[c]+'_'+mode+'_'+str(ix)+('a' if cap else 'q')
                    for r in read((G if cap else J)/(ii+'.jsonl')):
                        q=r['prompt'];key=(q,seed)
                        if c in same and mode in ['file','base']:
                            k=(c,seed,cap,q)
                            hs=tuple(hashlib.sha256(r[f].encode()).digest() for f in ['reply','completion'])
                            if mode=='file':hashes[k]=hs
                            else:
                                p=hashes.pop(k);v=ident[c]['exact' if cap else 'human'];v['trials']+=1
                                v['identical_final']+=int(p[0]==hs[0]);v['identical_completion']+=int(p[1]==hs[1])
                        if cap:
                            ok=check(r['reply'],r['answer']);kind=family(q)
                            if not ok:
                                typ='no_final_message' if not r['reply'] else 'no_answer_field' if not re.findall(r'Answer:\s*([^\n]+)',r['reply']) else 'wrong_value'
                                formats[c,mode][typ]+=1
                            sets['exact:'+kind,c][mode][key]=dict(x=float(ok))
                        else:
                            t=dict(a=float(r.get('adherence') or 1),h=float(r.get('coherence') or 1),
                                   empty=float(not r['reply']),cut=float(r['completion_tokens']>=r['max_new']),words=len(r['reply'].split()))
                            site=r['source_id'].split(':')[1];sets['site:'+site,c][mode][key]=t
                            sid=r['source_id'];assert sid in screen|collect
                            group='reserved' if sid in sealed.ids() else 'screen' if sid in screen else 'confirmation'
                            sets[group,c][mode][key]=t
    tables={}
    for (cat,c),group in sets.items():tables.setdefault(cat,{})[c]={m:compare(group['file'],group[m]) for m in ['base','prompt']}
    reserved={}
    for m in ['base','prompt']:
        scores={}
        for k in ['a','h']:
            by=collections.defaultdict(list)
            for c in C:
                g=sets['reserved',c]
                for (q,s),v in g['file'].items():by[q].append(v[k]-g[m][q,s][k])
            assert len(by)==16 and all(len(x)==10 for x in by.values())
            ls=[statistics.mean(v) for v in by.values()];mu=statistics.mean(ls);se=statistics.stdev(ls)/4
            scores[k]=dict(delta=mu,se=se,ci95_t15=[mu-2.13145*se,mu+2.13145*se])
        reserved[m]=scores
    sums={m:dict(sum((formats[c,m] for c in C),collections.Counter())) for m in ['file','base','prompt']}
    for m in sums:
        assert sum(sums[m].values())==round((1-a['means'][m]['x'])*a['ncap']*2*len(C))
    assert not hashes
    reuse={}
    for group,n,crit in [('screen',64,1.99834),('confirmation',48,2.01174),('reserved',16,2.13145)]:
        means={};columns={}
        for metric in ['a','h']:
            for mode in ['file','base','prompt']:
                by=collections.defaultdict(list)
                for c in C:
                    for (q,s),v in sets[group,c][mode].items():by[q].append(v[metric])
                assert len(by)==n and all(len(x)==2*len(C) for x in by.values())
                col={q:statistics.mean(v) for q,v in by.items()};columns[mode,metric]=col
                means.setdefault(mode,{})[metric]=statistics.mean(col.values())
        contrasts={}
        for ref in ['base','prompt']:
            for metric in ['a','h']:
                l,r=columns['file',metric],columns[ref,metric];assert l.keys()==r.keys()
                vals=[v-r[q] for q,v in l.items()];d=statistics.mean(vals);se=statistics.stdev(vals)/math.sqrt(n)
                contrasts.setdefault(ref,{})[metric]=dict(delta=d,se=se,ci95_t=[d-crit*se,d+crit*se])
                if group=='reserved':assert abs(d-reserved[ref][metric]['delta'])<1e-12
        reuse[group]=dict(questions=n,means=means,paired=contrasts)
    for mode in ['file','base','prompt']:
        for metric in ['a','h']:
            assert abs(sum(x['questions']*x['means'][mode][metric] for x in reuse.values())/128-a['means'][mode][metric])<1e-12
    res=dict(sha256=a['sha256'],identical_vector_source_comparison=dict(ident),reserved_paired=reserved,exact_error_totals=sums,
             human_selection_exposure=reuse,exact_errors={c:{m:dict(formats[c,m]) for m in ['file','base','prompt']} for c in C},public_groups=tables)
    (RES/'audit_detail.json').write_text(json.dumps(res,indent=2)+'\n')
    return res
