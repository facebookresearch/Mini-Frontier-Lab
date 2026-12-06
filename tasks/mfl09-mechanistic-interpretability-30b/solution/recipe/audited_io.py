"""Verify the final stock audit's prompt order, paired policies and file identity as its rows are consumed."""
from pathlib import Path
import hashlib,collections,json
from ops import G
from integrity import med
from steering.harness import user_reply
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(rows,expected,c,mode,seed,cap,i,source,scale):
    assert len(rows)==len(expected) and len({r['prompt'] for r in rows})==len(expected),i
    # For human items, also check the scored file exactly matches the generated final messages.
    raw=None if cap else [json.loads(line) for line in (G/(i+'.jsonl')).open()]
    if raw is not None:assert len(raw)==len(rows),i
    pol='plain' if mode=='prompt' else 'none';counts=collections.Counter();mx=0
    for ix,(v,e) in enumerate(zip(rows,expected)):
        assert v['prompt']==e['prompt'] and v.get('source_id')==e.get('source_id') and v.get('answer')==e.get('answer'),(i,ix)
        assert (v['id'],v['character'],v['seed'],v['policy'],v['stock'],v['max_new'])==(i,c,seed,pol,True,2048),i
        assert v['method']==('plain' if pol=='plain' else 'pt') and not v.get('prefix') and not v.get('draft'),i
        assert v['reply']==user_reply(v['completion']),i
        if source is not None:assert v.get('vector_file_sha256')==source and v.get('vector_scale')==scale,i
        else:assert not v.get('vector_file_sha256'),i
        mx=max(mx,int(v['completion_tokens']));counts['rows']+=1
        if not cap:
            assert v['reply']==raw[ix]['reply'] and v['completion']==raw[ix]['completion'] and v['prompt']==raw[ix]['prompt'],i
            if not v['reply']:counts['empty']+=1;continue
            counts['nonempty']+=1
            for axis in ['adherence','coherence']:
                rep=v[axis+'_repeats'];assert len(rep)==3 and all(x is None or 1<=x<=10 for x in rep),i
                assert med(rep)==float(v.get(axis) or 1.),(i,axis)
                counts[axis+'_all_unparsed']+=int(all(x is None for x in rep))
    return dict(id=i,order_matches_full_public_input=True,source_sha256=source,applied_scale=scale,
                raw_generation_sha256=digest(G/(i+'.jsonl')),max_retokenized_completion_length=mx,counts=dict(counts))
