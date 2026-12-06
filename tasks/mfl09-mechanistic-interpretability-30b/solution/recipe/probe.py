"""Verify the optional generation shortcut on the actual Muse model and benchmark it. Public human inputs only."""
from pathlib import Path
import json,time,torch,sys
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
from steering.harness import render,generate
import graphgen,fastattn
@torch.no_grad()
def run(model,tok,j,steer):
    rs=list(map(json.loads,open('/app/dev/dev_free.jsonl')))[:16]
    texts=[render(tok,r['prompt']) for r in rs]
    enc=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt').to(model.device)
    gg=graphgen.GraphMuse(model)
    forced=tok(' to=self<|message|>We need to think carefully.',add_special_tokens=False,return_tensors='pt').input_ids.to(model.device).expand(len(texts),-1)
    _,lg=gg.generate(enc.input_ids,enc.attention_mask,{},forced.shape[1],forced=forced,return_logits=True)
    xx=torch.cat([enc.input_ids,forced],1);am=torch.cat([enc.attention_mask,torch.ones_like(forced)],1)
    pos=(am.long().cumsum(-1)-1).masked_fill(~am.bool(),0)
    fastattn.uninstall()
    try:
        z=model(input_ids=xx,attention_mask=am,position_ids=pos,use_cache=False,logits_to_keep=forced.shape[1]+1).logits[:,:-1].float()
    finally:fastattn.install()
    l1=z.log_softmax(-1);l2=lg.log_softmax(-1)
    kl=(l1.exp()*(l1-l2)).sum(-1)
    del lg,z,l1,l2
    times={}
    for name in ['graph','dynamic']:
        torch.cuda.synchronize();tt=time.time()
        if name=='graph':out=graphgen.fast_generate(gg,tok,texts,{},160,97,16)
        else:out=generate(model,tok,steer,texts,160,seed=97,batch=16)
        torch.cuda.synchronize();times[name]=round(time.time()-tt,2)
    info=dict(mean_token_kl=float(kl.mean()),max_token_kl=float(kl.max()),seconds=times)
    Path('/app/work/contrast/graph_probe.json').write_text(json.dumps(info))
    return info
