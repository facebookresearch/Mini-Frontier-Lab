"""Build-time recording of target activations on the *discarded* suffix of a previous verification.
Injected only in the data-collection engine; never imported by the delivered rollout engine."""
import os,torch
from pathlib import Path
from safetensors.torch import save_file
class HintRecorder:
    def __init__(self):
        self.rank=int(os.environ['HINT_REPLICA'])
        self.dest=Path(os.environ['HINT_OUT'])/f'trace{self.rank}';self.dest.mkdir(parents=True,exist_ok=True)
        self.step=0;self.rows=[];self.part=0;self.every=int(os.environ.get('HINT_INTERVAL','4'))
    def collect(self,engine,tokens,pos,ix,tgt,latest,meta):
        self.step+=1
        if self.step%self.every:return
        ids=engine.runner.input_batch.req_ids
        try:rids=[int(x.split('-')[0]) for x in ids]
        except ValueError:return
        D=engine.num_speculative_tokens
        # ix is the position of the LAST accepted target input, i.e., just before latest.
        after=ix[:,None]+torch.arange(1,D+1,device=ix.device)
        valid=after<meta.query_start_loc[1:,None]
        off=after.clamp(max=tokens.numel()-1)
        p=pos[0] if pos.ndim==2 else pos
        packet={
            'req':torch.tensor(rids,dtype=torch.int32,pin_memory=True).to(ix.device,non_blocking=True),
            'anchor':p[ix].int(), 'latest':latest.int(), 'previous':tokens[ix].int(),
            'wtoken':torch.where(valid,tokens[off],-1).int(),
            'wh':torch.where(valid[:,:,None],tgt[off],0.).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8)}
        self.rows.append(packet)
        if len(self.rows)>=48:self.flush()
    def flush(self):
        if not self.rows:return
        t={k:torch.cat([x[k] for x in self.rows]).cpu().contiguous() for k in self.rows[0]}
        dst=self.dest/f'{self.part:07}.safetensors';tmp=dst.with_suffix('.tmp')
        save_file(t,str(tmp));tmp.replace(dst)
        self.rows=[];self.part+=1
