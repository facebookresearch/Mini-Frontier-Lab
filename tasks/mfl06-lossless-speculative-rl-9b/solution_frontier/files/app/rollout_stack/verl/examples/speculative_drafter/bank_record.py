"""Build-only collector of compact old-branch summaries at real verifier boundaries."""
import os,torch
from pathlib import Path
from safetensors.torch import save_file
from .counterfactual_bank import summarize

class BankRecorder:
    def __init__(self):
        self.dest=Path(os.environ['HINT_OUT'])/('trace'+os.environ['HINT_REPLICA'])
        self.dest.mkdir(parents=True,exist_ok=True)
        self.step=0;self.parts=0;self.rows=[]

    def collect(self,engine,tokens,pos,last,hidden,latest,meta,taps):
        self.step+=1
        if self.step%2:return
        req=engine.runner.input_batch.req_ids
        try:rids=[int(r.split('-')[0]) for r in req]
        except ValueError:return
        wt,latent,ci,cw=summarize(engine,tokens,last,hidden,meta,engine.num_speculative_tokens,taps=taps)
        p=pos[0] if pos.ndim==2 else pos
        self.rows.append(dict(req=torch.tensor(rids,device=last.device,dtype=torch.int32),
                   a=p[last].int(),previous=tokens[last].int(),latest=latest.int(),
                   token=wt,latent=latent,ids=ci,weights=cw))
        if len(self.rows)>=48:self.flush()

    def flush(self):
        if self.rows:
            data={k:torch.cat([x[k] for x in self.rows]).cpu().contiguous() for k in self.rows[0]}
            dst=self.dest/f'{self.parts:07}.safetensors';tmp=dst.with_suffix('.tmp')
            save_file(data,str(tmp));tmp.replace(dst);self.parts+=1;self.rows=[]
