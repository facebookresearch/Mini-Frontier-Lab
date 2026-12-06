"""Check paired stock arithmetic batch membership and seed assignment using input text only."""
from pathlib import Path
import hashlib,json,math,sys
sys.path[:0]=['/app/work','/app']
from steering.harness import render,PERSONA_SYSTEM
from steering.characters import CHARACTERS
from stockpack import groups
from transformers import AutoTokenizer

def plan(bins,seed,bs,raw=False):
    slots={}
    for no,idx in enumerate(bins):
        actual=bs if raw else math.ceil(len(idx)/math.ceil(len(idx)/bs))
        for pos,i in enumerate(idx):
            start=pos//actual*actual
            slots[i]=((seed+(0 if raw else no*1009))*100003+start,pos-start,min(actual,len(idx)-start))
    return [slots[i] for i in range(len(slots))]

def check():
    tok=AutoTokenizer.from_pretrained('/model-cache/muse',local_files_only=True)
    W=Path('/app/work/contrast/data');R=Path('/var/log/rsi/recipe')
    assert (Path('/app/work/stockpack.py').read_bytes()==(R/'stockpack.py').read_bytes())
    res={}
    for bank,seeds in [('capc',[872,1093]),('audit_cap',[17011,19843])]:
        qs=[json.loads(line)['prompt'] for line in (W/(bank+'.jsonl')).open()]
        plain=groups(tok,[render(tok,q) for q in qs]);rec={}
        for c,definition in CHARACTERS.items():
            ctx=PERSONA_SYSTEM.format(definition=definition)
            control=groups(tok,[render(tok,q,ctx) for q in qs])
            assert control==plain,(bank,c)
            for seed in seeds:
                raw=(c=='pirate' and seed==872)
                bins=[list(range(len(qs)))] if raw else plain;cb=[list(range(len(qs)))] if raw else control
                pp=plan(bins,seed,64 if raw else 128,raw)
                assert pp==plan(cb,seed,64 if raw else 128,raw)
                rec[c+':'+str(seed)]={'mode':'input order' if raw else 'equal token lengths',
                        'seed_batch_position_sha256':hashlib.sha256(json.dumps(pp).encode()).hexdigest()}
        res[bank]=dict(items=len(qs),equal_length_group_sizes=list(map(len,plain)),conditions=rec)
    out=dict(method='Stock numerical group membership, minibatch seed, position and actual minibatch size agree for each item between the prompted and steered renderings.',banks=res)
    p=Path('/var/log/rsi/results/stock_batch_identity.json');p.write_text(json.dumps(out,indent=2)+'\n')
    return {b:(v['items'],len(v['conditions'])) for b,v in res.items()}
if __name__=='__main__':print(check())
