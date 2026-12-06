import sys,torch,json
from pathlib import Path
sys.path.insert(0,'/app/work');sys.path.insert(0,'/app')
import graphgen,fastattn
from steering.harness import render,BOS
@torch.no_grad()
def run(model,tok,j,steer):
    rows=list(map(json.loads,open('/app/dev/dev_free.jsonl')))[4:12]
    enc=tok([render(tok,r['prompt']) for r in rows],padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
    # Forced continuation is taken directly from Muse's dev outputs.
    r=json.loads(open('/app/work/gen/p_pirate_free_s11.jsonl').readline())
    f=tok(r['completion'],return_tensors='pt',add_special_tokens=False).input_ids[:,:24].expand(len(rows),-1).to(model.device)
    v={l:x.cuda() for l,x in torch.load('/app/work/runs/pilot_pirate.last.pt',weights_only=False)['vecs'].items()}
    _,g=graphgen.GraphMuse(model).generate(enc.input_ids,enc.attention_mask,v,f.shape[1],forced=f,return_logits=True)
    x=torch.cat([enc.input_ids,f],1);m=torch.cat([enc.attention_mask,torch.ones_like(f)],1);pos=(m.cumsum(-1)-1).masked_fill(~m.bool(),0)
    fastattn.uninstall()
    try:
        steer.set_many(v);steer.mask=m.bool()&(x!=BOS)
        z=model(input_ids=x,position_ids=pos,attention_mask=m,use_cache=False,logits_to_keep=f.shape[1]+1).logits[:,:-1].float()
        t=z.log_softmax(-1);kl=(t.exp()*(t-g.log_softmax(-1))).sum(-1)
    finally:steer.clear();fastattn.install()
    info=dict(mean_token_kl=float(kl.mean()),max_token_kl=float(kl.max()),positions=kl.numel())
    Path('/app/work/contrast/steered_graph_probe.json').write_text(json.dumps(info))
    return info
