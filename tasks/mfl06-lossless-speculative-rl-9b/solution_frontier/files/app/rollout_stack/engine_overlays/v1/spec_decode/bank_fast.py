# SPDX-License-Identifier: Apache-2.0
"""Compact evaluation of the *proposal-only* rejected-branch adapter.

Project the shared query/gate inputs together. A single program attends to
the (at most eight) old states, and fills the entries of the sparse lexical
prior. The list of addresses is unchanged throughout this draft; all other
addresses need clearing only once per path, before drawing any tokens.
"""
import torch
from torch.nn import functional as F
from vllm.triton_utils import triton,tl
from .mtp_continuation import _rms_norm

@triton.jit
def _seg(a,af,b,bf):
    return tl.where(bf,b,a+b),af|bf

@triton.jit
def _read(P,K,V,E,Word,Tok,TokenTable,Run,Pos,Agree,GateTail,GateBias,DepthBias,
          Codes,Weights,Prior,Mix,StateGain,Out,
          D:tl.constexpr,M:tl.constexpr,H:tl.constexpr,HS:tl.constexpr,VOC:tl.constexpr,
          STEP:tl.constexpr,TOP:tl.constexpr,SZ:tl.constexpr):
    r=tl.program_id(0);j=tl.arange(0,H);k=tl.arange(0,128);y=tl.arange(0,256)
    tok=tl.load(Tok+r)
    old=tl.load(Word+r*M+j,j<M,other=-1);valid=(j<M)&(old>=0)
    prev=tl.load(Run+r*M+j-1,(j>0)&(j<M),other=0.)
    run=tl.where(valid&(old==tok)&(old<VOC),prev+1.,0.)
    tl.store(Run+r*M+j,run,j<M)
    query=tl.load(P+r*HS+k).to(tl.float32)
    query=(query*tl.rsqrt(tl.sum(query*query,0)/128.+1.e-6)).to(tl.bfloat16)
    key=tl.load(K+(r*M+j[:,None])*128+k[None,:],j[:,None]<M,other=0.)
    e=tl.load(E+(r*M+j[:,None])*128+k[None,:],j[:,None]<M,other=0.)
    cur=tl.load(TokenTable+tok*128+k)
    a=tl.sum((key*query[None,:]).to(tl.bfloat16).to(tl.float32),1)*(128**-.5)
    a+=tl.load(Pos+STEP*8+j,j<M,other=0.).to(tl.float32)+tl.load(Agree).to(tl.float32)*run
    a+=tl.load(Agree+1).to(tl.float32)*(tl.sum((cur[None,:]*e).to(tl.float32),1)/128.)
    a=tl.where(valid,a,-1.e5)
    ex=tl.exp(a-tl.max(a,0))
    att=(ex/tl.sum(ex,0))*valid.to(tl.float32)
    val=tl.load(V+(r*M+j[:,None])*256+y[None,:],j[:,None]<M,other=0.)
    raw=tl.sum((att.to(tl.bfloat16)[:,None]*val).to(tl.bfloat16).to(tl.float32),0).to(tl.bfloat16)
    live=(tl.sum(valid.to(tl.int32),0)>0).to(tl.float32)
    for t in tl.static_range(3):
        g=tl.load(P+r*HS+384+t).to(tl.float32)+tl.load(GateBias+t).to(tl.float32)
        gt=tl.load(GateTail+t*256+y).to(tl.float32)
        g=(g+tl.sum(gt*raw.to(tl.float32),0)).to(tl.bfloat16).to(tl.float32)+tl.load(DepthBias+STEP*3+t).to(tl.float32)
        gg=tl.sigmoid(g)*live
        if t==0:tl.store(StateGain+r,gg)
        else:tl.store(Mix+r*2+t-1,gg)
    select=tl.load(P+r*HS+128+y).to(tl.float32)
    tl.store(Out+r*256+y,raw*(2.*tl.sigmoid(select)).to(tl.bfloat16))
    # Reduce duplicate local IDs across previous branches, once per depth.
    t=tl.arange(0,SZ);n=M*TOP
    code=tl.load(Codes+r*n+t,t<n,other=0)
    local=code>>8;branch=(code&255)//TOP
    pp=tl.load(Weights+r*n+t,t<n,other=0.).to(tl.float32)*tl.gather(att,branch,0)
    lo=tl.gather(local,tl.maximum(t-1,0),0);hi=tl.gather(local,tl.minimum(t+1,SZ-1),0)
    first=(t==0)|(lo!=local)
    total,flag=tl.associative_scan((pp,first),0,_seg)
    last=(t==n-1)|(hi!=local)
    tl.store(Prior+r*VOC+local,total,(t<n)&last)

def initialize(s):
    m=s.student;b=m.bank;w=m.head.in_features
    combined=b.query.weight.new_zeros((400,w))
    combined[:128].copy_(b.query.weight);combined[128:384].copy_(b.selector.weight)
    combined[384:387].copy_(b.gate.weight[:,:w])
    t=F.rms_norm(F.linear(m.embed.weight,b.token.weight).float(),(128,),eps=1e-6).bfloat16()
    return (combined,t,F.linear(t,b.lex_value.weight),b.gate.weight[:,w:].contiguous())

def prepare(s,latent,wt,ci,cw):
    m=s.student
    if not hasattr(s,'_bank_fast_weights'):s._bank_fast_weights=initialize(s)
    mix,t,lex,tail=s._bank_fast_weights
    k,v=m.bank.read(latent).split((128,256),-1)
    ids=wt.clamp(0,m.vocab).long();e=t[ids]
    k=F.rms_norm((k+e).float(),(128,),eps=1e-6).bfloat16();v=v+lex[ids]
    b,M,top=ci.shape;n=M*top
    code=(ci.flatten(1).int()*256+torch.arange(n,device=ci.device,dtype=torch.int32)).sort(dim=1).values
    ws=cw.flatten(1).gather(1,(code&255).long()).contiguous()
    prior=torch.zeros((b,m.vocab),device=k.device,dtype=torch.float32)
    run=torch.zeros((b,M),device=k.device,dtype=torch.float32)
    return k,v.contiguous(),e,code,ws,prior,run,top

def consult(s,state,tok,wt,prepared,d):
    m=s.student;b=m.bank
    key,val,e,code,ws,prior,run,top=prepared
    mix,t,lex,tail=s._bank_fast_weights
    x=F.rms_norm(state.float(),(state.shape[1],),eps=1e-6).bfloat16()
    proj=F.linear(x,mix);n,M=wt.shape;rd=state.new_empty(n,256)
    gain=state.new_empty((n,1));bg=state.new_empty((n,2),dtype=torch.float32)
    _read[(n,)](proj,key,val,e,wt,tok,t,run,b.position,b.agreement,tail,b.gate.bias,b.bias,
          code,ws,prior,bg,gain,rd,s.depth,M,triton.next_power_of_2(M),proj.stride(0),
          m.vocab,d,top,triton.next_power_of_2(M*top),num_warps=4)
    return state+b.out(rd)*gain,prior,bg
