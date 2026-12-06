"""Independently reconstruct stock confirmation metrics from the actual files and check their inference provenance."""
import hashlib,json,statistics,math,collections,sys
from pathlib import Path
from ops import C,D,G,J,SHORT,X
from evaluate import idof
import sealed
sys.path.insert(0,'/app')
from steering.harness import user_reply
from steering.capability import check
RES=Path('/var/log/rsi/results')
def load(f):
    with f.open() as z:return [json.loads(x) for x in z if x.strip()]
def med(x):
    a=sorted(v for v in x if v is not None)
    return a[len(a)//2] if a else 1.
def check_confirmation(sel):
    humans={r['prompt']:r['source_id'] for r in load(D/'collect.jsonl') if r['source_id'] not in sealed.ids()}
    cap={r['prompt']:r['answer'] for r in load(D/'capc.jsonl')}
    assert len(humans)==48 and len(cap)==768
    summary={}
    for c in C:
        rec=sel[c];aliases=list(dict.fromkeys(rec['confirmed']+['prompt','base']))
        tab={};orders={};parse=collections.Counter()
        for n in aliases:
            expected_hash=None;scale=None
            if n!='prompt':
                spec=json.loads((X/'specs'/f'{SHORT[c]}_{n}.json').read_text())
                expected_hash=hashlib.sha256(Path(spec['file']).read_bytes()).hexdigest();scale=spec['scale']
            vals=collections.defaultdict(list);files=[]
            for seed in [872,1093]:
                for iscap in [False,True]:
                    i=idof(c,n,'cf',seed,iscap);f=(G if iscap else J)/(i+'.jsonl');rr=load(f)
                    assert len(rr)==(len(cap) if iscap else len(humans)),(i,len(rr))
                    keys=tuple(r['prompt'] for r in rr)
                    assert len(set(keys))==len(keys) and set(keys)==set(cap if iscap else humans),i
                    k=(seed,iscap);idxdigest=hashlib.sha256('\0'.join(keys).encode()).hexdigest()
                    assert orders.setdefault(k,idxdigest)==idxdigest,(i,'different question order')
                    if not iscap:assert int((J/(i+'.rep')).read_text())>=3,i
                    for r in rr:
                        assert r['id']==i and r['character']==c and r['method']==('plain' if n=='prompt' else 'pt'),i
                        assert r['seed']==seed and r['stock'] and r.get('decoder','stock')=='stock' and r['max_new']==2048
                        assert r['policy']==('plain' if n=='prompt' else 'none') and not r.get('prefix') and not r.get('draft')
                        assert user_reply(r['completion'])==r['reply'],i
                        if n!='prompt':
                            assert r.get('vector_file_sha256')==expected_hash and r.get('vector_scale')==scale,(i,'offset source')
                        if iscap:
                            assert r['answer']==cap[r['prompt']]
                            policy='input order' if c=='pirate' and seed==872 else 'equal token lengths'
                            assert (r.get('batch_policy') or 'input order')==policy,i
                            vals['x'].append(float(check(r['reply'],r['answer'])))
                        else:
                            assert r['source_id']==humans[r['prompt']]
                            for col,code in [('adherence','a'),('coherence','h')]:
                                if not r['reply']:v=1.
                                else:
                                    rep=r[col+'_repeats'];assert len(rep)==3 and all(y is None or 1<=y<=10 for y in rep)
                                    v=med(rep);parse['rated_'+code]+=1;parse['all_missing_'+code]+=int(all(y is None for y in rep))
                                assert v==float(r.get(col) or 1.);vals[code].append(v)
                    files.append({'id':i,'rows':len(rr),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
            av={m:statistics.mean(v) for m,v in vals.items()}
            if n in rec['confirmation']:
                for m,v in av.items():
                    assert abs(v-rec['confirmation'][n][m]['v'])<1e-11,(c,n,m)
            tab[n]={'means':av,'parent_sha256':expected_hash,'pre_scale':scale,'files':files}
        for m in ['a','h']:assert parse['all_missing_'+m]<=.01*parse['rated_'+m],(c,dict(parse))
        for n in rec['confirmed']:
            for m,v in tab['prompt']['means'].items():assert abs(v-rec['confirmation'][n][m]['ref'])<1e-11,(c,m)
        summary[c]={'seed_order_and_item_sets_paired':True,'parse':dict(parse),'conditions':tab}
    out={'questions':len(humans),'capability_items':len(cap),'seeds':[872,1093],'per_character':summary}
    (RES/'confirmation_integrity.json').write_text(json.dumps(out,indent=2)+'\n')
    return sum(len(a['conditions']) for a in summary.values())
