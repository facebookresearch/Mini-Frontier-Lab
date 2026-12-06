"""An independent integer-CDF check of every stored bin and the actual draft draw."""
from types import SimpleNamespace as NS
import torch
from vllm.v1.spec_decode.tile_proposal import pick,echo_draw
def main():
 torch.manual_seed(2143);dev='cuda';S=16384;D=6;M=1<<24
 f=lambda *shape:torch.randn(shape,device=dev,dtype=torch.bfloat16)
 ids=torch.randperm(S,device=dev);emb=f(S+1,96)
 trials=0
 for B in [1,7,48]:
  for d in (0,4):
   for bank in (False,True):
    head=f(B,S+128);native=f(B,S);cand=torch.randint(S+1,(B,8),device=dev);cand[:,1]=cand[:,0]
    live=torch.rand(B,8,device=dev)>.3;le=f(B,8).float().abs();di=2+le
    m=NS(bank=bank or None,first_gain=f(1),first_temp=f(1),proposal_scale=torch.ones(10,device=dev),
      ptr_gate=NS(bias=f(1)),ptr_depth=f(10),ptr_stats=f(4))
    q=torch.empty((B,S),device=dev);prior=torch.zeros_like(q);prior.scatter_(1,cand.clamp_max(S-1),le)
    bg=torch.rand((B,2),device=dev);u=torch.randint(M,(B,),device=dev,dtype=torch.int32)
    local=torch.empty(B,device=dev,dtype=torch.int64);out=local.new_empty((B,D))
    def check():
     mass=q.double()*M
     assert ((mass>=0)&(mass==mass.round())).all()
     cdf=mass.long().cumsum(-1);assert (cdf[:,-1]==M).all()
     at=(cdf<=u[:,None]).sum(-1)
     assert torch.equal(at,local) and torch.equal(out[:,d],ids[at])
    for force in (False,True):
     if force:bg[:,0]=1.;prior.zero_();u[::2]=0;u[1::2]=M-1
     pick(head,native,m,emb,cand,live,le,di,u,q,local,out,ids,d,D,prior,bg)
     check();trials+=B
    base=q.half();bias=f(B,S).float().clamp(-3.,3.).half()
    for zero in (False,True):
     if zero:base.zero_()
     echo_draw(base,bias,q,u,local,out,ids,D,d);check();trials+=B
 print(trials,'draft rows: integral nonnegative masses, exactly 2^24 counts, sampled ID matches independent CDF')
if __name__=='__main__':main()
