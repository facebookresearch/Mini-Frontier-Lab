"""Labels from live verification. This module is copied into a build-only import tree."""
import os
from pathlib import Path
import torch
from safetensors.torch import save_file

class EchoRecorder:
 def __init__(self,search):
  self.s=search;p=search.proposals;D,C,V=p.probs.shape
  self.D,self.C,self.V,self.H,self.K=D,C,V,3,16
  def mem(*tail,dtype):
   return torch.zeros((C,self.H,D,*tail),device=p.probs.device,dtype=dtype)
  self.hist=dict(ids=mem(32,dtype=torch.int16),pq=mem(32,2,dtype=torch.float16),rep=mem(64,dtype=torch.uint8),
       tok=mem(dtype=torch.int16),pos=mem(dtype=torch.int32),good=mem(dtype=torch.bool),comm=mem(dtype=torch.bool))
  self.buf=[];self.n=0;self.part=0;self.step=0;self.rank=int(os.environ['ECHO_RANK'])
  self.root=Path(os.environ['ECHO_TRAIN_DATA']);self.root.mkdir(parents=True,exist_ok=True);self.stride=int(os.environ.get('ECHO_TRAIN_STRIDE','12'))
 def reset(self,ix):self.hist['good'].index_fill_(0,ix,False)
 def observe(self,engine,slots,tokens,pos,take,meta):
  self.step+=1;p=self.s.proposals;previous=getattr(engine,'_prior_target_rows',None)
  if previous is None or getattr(p,'echo_source',None) is None or not hasattr(p,'path_read'):return
  logits,cu=previous;B=len(slots);D=self.D;K=self.K;dev=slots.device
  src=p.echo_source[:B].long();d=torch.arange(D,device=dev);lo=torch.nn.functional.pad(cu[:B-1],(1,0)).long()
  n=cu[:B]-lo;ok=(d[None,:]<n[:,None]-1)&(src[:,None]>=0)
  start=meta.query_start_loc[1:B+1]-n;row=(lo[:,None]+d).clamp(0,len(logits)-1);at=(start[:,None]+d).long().clamp(0,len(tokens)-1)
  full=self.s.model.draft_vocab_ids.long();x=logits[row[:,:,None],full[None,None,:]].float();teacher=x.softmax(-1)
  proposal=p.probs[:,src.clamp_min(0)].transpose(0,1);tt=teacher.topk(32,-1).indices;qt=proposal.topk(K,-1).indices
  candidate=torch.cat((tt[:,:,:K],qt),-1);pq=torch.stack((teacher.gather(-1,candidate),proposal.gather(-1,candidate)),-1).half()
  duplicate=(qt[:,:,:,None]==tt[:,:,None,:K]).any(-1);candidate[:,:,K:].masked_fill_(duplicate,self.V)
  rep=p.path_read[:,src.clamp_min(0)].transpose(0,1)
  word=p.inverse_vocab[tokens[at].long()].short();nextword=p.inverse_vocab[tokens[(at+1).clamp_max(len(tokens)-1)].long()]
  ok=ok&(nextword>=0);observed=nextword.clamp_min(0).long()
  positions=pos[start.long().clamp(0,len(tokens)-1)].int()[:,None]+d
  now=dict(ids=candidate.short(),pq=pq,rep=rep,tok=word,pos=positions.int(),good=ok,comm=at<=take[:,None]);ss=slots.long()
  if self.step%self.stride==0:
   past={k:v[ss].flatten(1,2) for k,v in self.hist.items()}
   gather=past['ids'].long().flatten(1).clamp_max(self.V-1)[:,None,:].expand(-1,D,-1)
   read=torch.cat((tt,observed[:,:,None]),-1)
   # A shortlisted past label is a proposal feature. The learning target at
   # a new row retains the full policy normalizer and its outside mass.
   support=(x.logsumexp(-1)-logits.float().logsumexp(-1)[row]).exp().clamp(0.,1.)
   groups=torch.tensor([self.rank*10000+int(r.split('-')[0]) for r in p.req_ids],device=dev,dtype=torch.int32)
   ex=dict(**{'h_'+k:v for k,v in past.items()},c_rep=rep,c_tok=word,c_pos=positions.int(),valid=ok,ctop=qt[:,:,0].short(),cmax=proposal.amax(-1).half(),
        top=read.short(),q=proposal.gather(-1,read).half(),p=(teacher.gather(-1,read)*support[:,:,None]).half(),
        hq=proposal.gather(-1,gather).reshape(B,D,-1,2*K).half(),group=groups)
   self.buf.append({k:v.cpu().contiguous() for k,v in ex.items()});self.n+=B
   if self.n>=640:
    path=self.root/f'worker{self.rank}-{self.part:06}.safetensors'
    save_file({k:torch.cat([z[k] for z in self.buf]) for k in self.buf[0]},str(path.with_suffix('.tmp')))
    path.with_suffix('.tmp').replace(path);self.buf=[];self.n=0;self.part+=1
  for k,z in self.hist.items():
   for h in range(self.H-1,0,-1):z[ss,h]=z[ss,h-1]
   z[ss,0]=now[k]

def save_rep(p,state,d):
 if not hasattr(p,'path_read'):
  D,C,_=p.probs.shape;p.path_read=torch.zeros((D,C,64),device=state.device,dtype=torch.uint8)
 k=state[:,::(state.shape[1]//64)][:,:64].float();k*=torch.rsqrt(k.square().mean(-1,keepdim=True)+1.e-6)
 p.path_read[d,:len(state)].copy_(k.to(torch.float8_e4m3fn).view(torch.uint8))
