# SPDX-License-Identifier: Apache-2.0
"""Proposal-only fused inference; never used for the policy forward or log-probs."""
import torch
from torch.nn import functional as F
from vllm.triton_utils import tl,triton
from .mtp_continuation import _gated, _rms_norm

@triton.jit
def _entry(State,Weight,Emb,Token,Ctx,Gate,Bias,Out,W:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);i=tl.arange(0,BL);ok=i<W
    s=tl.load(State+r*W+i,ok,other=0.).to(tl.float32)
    s*=tl.rsqrt(tl.sum(s*s,0)/W+1.e-6)
    s*=tl.load(Weight+i,ok,other=0.).to(tl.float32)
    tok=tl.load(Token+r)
    s+=tl.load(Emb+tok*W+i,ok,other=0.).to(tl.float32)
    s+=tl.load(Ctx+r*W+i,ok,other=0.).to(tl.float32)*tl.load(Gate+i,ok,other=0.).to(tl.float32)
    s+=tl.load(Bias+i,ok,other=0.).to(tl.float32)
    tl.store(Out+r*W+i,s,ok)

@triton.jit
def _consult(Query,Mem,Ok,Rel,Out,W:tl.constexpr,H:tl.constexpr,D:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);h=tl.program_id(1);j=tl.arange(0,BL);i=tl.arange(0,D)
    q=tl.load(Query+(r*H+h)*D+i).to(tl.float32)
    q*=tl.rsqrt(tl.sum(q*q,0)/D+1.e-6)
    kp=Mem+(r*W+j[:,None])*(2*H*D)+h*D+i[None,:]
    k=tl.load(kp,j[:,None]<W,other=0.).to(tl.float32)
    prod=tl.sum(k*q[None,:],1)*tl.rsqrt(tl.sum(k*k,1)/D+1.e-6)*(D**-.5)
    prior=tl.load(Rel+h*W+j,j<W,other=0.).to(tl.float32)
    mask=tl.load(Ok+r*W+j,j<W,other=0)
    logit=tl.where(mask,prod+prior,-1.e6)
    att=tl.where(mask,tl.exp(logit-tl.max(logit,0)),0.)
    att=att/tl.maximum(tl.sum(att,0),1.e-20)
    val=tl.load(kp+H*D,j[:,None]<W,other=0.).to(tl.float32)
    tl.store(Out+(r*H+h)*D+i,tl.sum(att[:,None]*val,0))

@triton.jit
def _pick(Head,Native,Pemb,Cand,Alive,Lens,Dist,Stats,Gbias,Dbias,Gain,Temp,
          Scales,Noise,Store,Local,Out,Vids,step:tl.constexpr,V:tl.constexpr,DO:tl.constexpr,
          D:tl.constexpr,HS:tl.constexpr,BL:tl.constexpr,CAL:tl.constexpr,
          Prior=None,PriorGain=None,BANK:tl.constexpr=False,CalBias=None,GAP:tl.constexpr=False):
    r=tl.program_id(0);j=tl.arange(0,8);k=tl.arange(0,128)
    c=tl.load(Cand+(r*8+j)*D+(step if D!=1 else 0))
    alive=tl.load(Alive+r*8+j)
    valid=alive & (c<V)
    # Query and gate are extra rows in the small, frozen output matrix.
    qq=tl.load(Head+r*HS+V+k,k<96,other=0.).to(tl.float32)
    qq*=tl.rsqrt(tl.sum(qq*qq,0)/96.+1.e-6)
    ke=tl.load(Pemb+c[:,None]*96+k[None,:],k[None,:]<96,other=0.).to(tl.float32)
    dot=tl.sum(ke*qq[None,:],1)*(96**-.5)
    n=tl.load(Lens+r*8+j)+step
    dist=tl.load(Dist+r*8+j)
    a=dot+n*tl.load(Stats).to(tl.float32)+dist*tl.load(Stats+1).to(tl.float32)
    a=tl.where(valid,a,-1.e6)
    e=tl.where(valid,tl.exp(a-tl.max(a,0)),0.)
    gn=tl.max(tl.where(valid,n,0.),0)
    gd=tl.min(tl.where(valid,dist,16.),0)
    gt=tl.load(Head+r*HS+V+96).to(tl.float32)+tl.load(Gbias).to(tl.float32)+tl.load(Dbias+step).to(tl.float32)
    correction=1.
    if GAP:
        group:tl.constexpr=0 if step<=1 else 1 if step<=3 else 2
        cp=Head+r*HS+V+97+group*6
        cb=CalBias+step*6
        gt+=1.7*(2.*tl.sigmoid(2.*(tl.load(cp+4).to(tl.float32)+tl.load(cb+4).to(tl.float32)))-1.)
        correction=1.+.85*(2.*tl.sigmoid(2.*(tl.load(cp+5).to(tl.float32)+tl.load(cb+5).to(tl.float32)))-1.)
    g=tl.where(tl.sum(valid.to(tl.int32),0)>0,tl.sigmoid(gt+gn*tl.load(Stats+2)+gd*tl.load(Stats+3)),0.)
    pi=e*(g/tl.maximum(tl.sum(e,0),1.e-20))
    i=tl.arange(0,BL);on=i<V
    logits=tl.load(Head+r*HS+i,on,other=-float('inf')).to(tl.float32)
    if step==0:
        logits=tl.where(on,logits*(tl.load(Gain).to(tl.float32)*correction)+tl.load(Native+r*V+i,on,other=0.).to(tl.float32)*tl.load(Temp).to(tl.float32),-float('inf'))
    if CAL:logits=logits*tl.load(Scales+step).to(tl.float32)
    if GAP:
        gap=tl.max(logits,0)-logits
        z=tl.full((BL,),0.,tl.float32)
        for t in tl.static_range(4):
            a=0. if t==0 else 1.25 if t==1 else 3.5 if t==2 else 7.
            vgap=tl.maximum(gap-a,0.)
            if t!=3:
                cap=1.25 if t==0 else 2.25 if t==1 else 3.5
                vgap=tl.minimum(vgap,cap)
            ac=2.*tl.sigmoid(2.*(tl.load(cp+t).to(tl.float32)+tl.load(cb+t).to(tl.float32)))-1.
            z-=vgap*(1.+.55*ac)
        logits=z
    e0=tl.exp(logits-tl.max(logits,0))
    p=e0*((1.-g)/tl.sum(e0,0))
    for m in tl.static_range(8):
        candidate=tl.load(Cand+(r*8+m)*D+(step if D!=1 else 0))
        addition=tl.sum(tl.where(j==m,pi,0.),0)
        p+=tl.where(i==candidate,addition,0.)
    if BANK:
        rho=tl.load(PriorGain+2*r).to(tl.float32);power=tl.load(PriorGain+2*r+1).to(tl.float32)
        side=tl.load(Prior+r*V+i,on,other=0.).to(tl.float32)*tl.exp(power*(logits-tl.max(logits,0)))
        p=p*(1.-rho)+rho*side/tl.maximum(tl.sum(side,0),1.e-30)
    ps=tl.cumsum(p.to(tl.float64),0)
    high=tl.minimum(16777216.,tl.floor(ps*(16777216./tl.max(ps,0))+.5)).to(tl.int32)
    high=tl.where(i>=V-1,16777216,high)
    low=tl.where(i>0,tl.gather(high,tl.maximum(i-1,0),0),0)
    tl.store(Store+r*V+i,(high-low).to(tl.float32)*(1./16777216.),on)
    u=tl.load(Noise+r)
    token=tl.sum((on&(high<=u)).to(tl.int32),0)
    tl.store(Out+r*DO+step,tl.load(Vids+token))
    tl.store(Local+r,token)
    tl.store(Alive+r*8+j,alive&(c==token))

def fast_path(sampler,h,z,f,latest,recent,ok,ptr,nmatch,dist):
    m=sampler.student
    v=sampler.vocab;D=sampler.depth;rows=h.shape[0];width=m.norm.weight.numel()
    # Keep learned parameters frozen, including these two derived matrices.
    if not hasattr(sampler,'projected_tokens'):
        sampler.projected_tokens=F.linear(m.embed.weight,m.token_proj.weight)
        sampler.readout=m.head.weight.new_zeros((v+128,width))
        sampler.readout[:v].copy_(m.head.weight)
        sampler.readout[v:v+96].copy_(m.ptr_q.weight)
        sampler.readout[v+96:v+97].copy_(m.ptr_gate.weight)
    def norm(x,weight):
        o=torch.empty_like(x)
        _rms_norm[(rows,)](x,weight,o,width,1.e-6,True,triton.next_power_of_2(width))
        return o
    def block(x,layer):
        gate=F.linear(norm(x,layer.norm.weight),layer.gate_up.weight)
        expansion=gate.shape[1]//2
        gated=x.new_empty((rows,expansion))
        _gated[(rows,)](gate,gated,expansion,triton.next_power_of_2(expansion))
        return torch.addmm(x,gated,layer.down.weight.t())
    x=m.anchor(torch.cat((F.rms_norm(h,(4096,),eps=1.e-6),F.rms_norm(z,(4096,),eps=1.e-6),f,m.embed(latest)),-1))
    ctx=norm(block(norm(x,m.anchor_norm.weight),m.anchor_block),m.context_norm.weight)
    native=F.linear(z,sampler.model.draft_head.weight)
    noise=torch.randint(1<<24,(D,rows),device=h.device,dtype=torch.int32)
    ids=sampler.model.draft_vocab_ids
    out=torch.zeros((rows,D),dtype=ids.dtype,device=h.device)
    local=torch.empty_like(latest);alive=nmatch>0
    state=ctx
    for d in range(sampler.horizon):
        if d:
            entered=torch.empty_like(ctx)
            _entry[(rows,)](state,m.norm.weight,sampler.projected_tokens,local,ctx,m.context_gate[d-1],
                            m.step_embed[d-1],entered,width,triton.next_power_of_2(width))
            query=F.linear(entered,m.query.weight)
            pool=torch.empty_like(query)
            _consult[(rows,m.nh)](query,recent,ok,m.rel,pool,m.window,m.nh,m.hd,triton.next_power_of_2(m.window))
            state=torch.addmm(entered,pool,m.value_out.weight.t())
            for layer in m.blocks_at(d-1):state=block(state,layer)
        head=F.linear(norm(state,m.out_norm.weight),sampler.readout)
        _pick[(rows,)](head,native,m.ptr_emb.weight,ptr,alive,nmatch,dist,m.ptr_stats,
                       m.ptr_gate.bias,m.ptr_depth,m.first_gain,m.first_temp,m.proposal_scale if m.proposal_scale is not None else m.first_gain,noise[d],
                       sampler.proposals.probs[d],local,out,ids,d,v,D,ptr.shape[-1],
                       head.stride(0),triton.next_power_of_2(v),m.proposal_scale is not None,num_warps=16)
    return out
