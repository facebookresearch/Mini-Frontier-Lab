# SPDX-License-Identifier: Apache-2.0
"""Proposal-only angular search over earlier positions of the same request."""
import torch,triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
@triton.jit
def _bits(X,Out,S:tl.constexpr):
    r=tl.program_id(0);j=tl.arange(0,256);v=tl.load(X+r*S+j)>0
    u=tl.reshape(v.to(tl.uint32)<<(j%32),(8,32))
    tl.store(Out+r*8+tl.arange(0,8),tl.sum(u,1))
def bits(x):
    y=torch.empty((len(x),8),dtype=torch.int32,device=x.device)
    _bits[(len(x),)](x,y,x.stride(0))
    return y
@triton.jit(do_not_specialize=["L","NT"])
def _search(Bank,Text,Live,Slots,Anchor,Next,Qt,Tiles,L,LIVE:tl.constexpr,NT,BL:tl.constexpr):
    r=tl.program_id(0);tile=tl.program_id(1);slot=tl.load(Slots+r);a=tl.load(Anchor+r).to(tl.int32)
    j=tile*BL+tl.arange(0,BL);k=tl.arange(0,8);valid=(j>=1)&(j<=a-8)&(j<L)
    offset=slot*L
    rp=tl.load(Bank+(offset+a)*8+k,(a>=0)&(a<L),other=0)
    rq=tl.load(Qt+r*8+k)
    t=tl.load(Next+r)
    at=(r*2*NT+tile)*8+tl.arange(0,8)
    if tile*BL<=a-8:
        if LIVE:valid=valid & (tl.load(Live+offset+j,valid,other=0)!=0) & (tl.load(Live+offset+j-1,valid,other=0)!=0)
        cur=tl.load(Bank+(offset+j[:,None])*8+k[None,:],valid[:,None],other=0)
        prev=tl.load(Bank+(offset+j[:,None]-1)*8+k[None,:],valid[:,None],other=0)
        s0=256-tl.sum(libdevice.popc((cur^rq[None,:]).to(tl.int32)).to(tl.int32),1)
        s1=256-tl.sum(libdevice.popc((prev^rp[None,:]).to(tl.int32)).to(tl.int32),1)
        ok=(tl.load(Text+offset+j,valid,other=-1)==t)
        rank0=tl.where(valid,((2*s0+s1+ok.to(tl.int32)*16)<<15)+j,-1)
        rank1=tl.where(valid&ok,((2*s1+s0)<<15)+j,-1)
        tl.store(Tiles+at,tl.topk(rank0,8));tl.store(Tiles+at+NT*8,tl.topk(rank1,8))
    else:
        tl.store(Tiles+at,-1);tl.store(Tiles+at+NT*8,-1)
def search(bank,text,slots,anchor,latest,query,limit=None,live=None):
    length=bank.shape[1]
    tiles=triton.cdiv(min(length,limit or length),256)
    tmp=torch.empty((len(slots),2,tiles*8),dtype=torch.int32,device=bank.device)
    _search[(len(slots),tiles)](bank,text,live if live is not None else text,slots,anchor,latest,query,tmp,length,live is not None,tiles,256,num_warps=4)
    score=tmp.topk(8,dim=-1).values.flatten(1)
    return (score&32767).masked_fill(score<0,-1), (score>>15).short()

@triton.jit
def _write_sigs(Plane,Pos,Starts,Take,Slots,Dest,L:tl.constexpr):
    r=tl.program_id(0);j=tl.program_id(1)*16+tl.arange(0,16)
    ix=tl.load(Starts+r)+j;e=tl.minimum(tl.load(Starts+r+1),tl.load(Take+r)+1)
    p=tl.load(Pos+ix,ix<e,other=-1);valid=(ix<e)&(p>=0)&(p<L)
    k=tl.arange(0,8);slot=tl.load(Slots+r)
    val=tl.load(Plane+ix[:,None]*8+k[None,:],valid[:,None],other=0)
    tl.store(Dest+(slot*L+p[:,None])*8+k[None,:],val,valid[:,None])

@triton.jit
def _follow(Text,Slots,Anchor,Pos,Path,Follow,L:tl.constexpr,STEP:tl.constexpr,D:tl.constexpr):
    r=tl.program_id(0);i=tl.arange(0,16);slot=tl.load(Slots+r);a=tl.load(Anchor+r)
    p=tl.load(Pos+r*16+i)
    if STEP==0:x=tl.load(Text+slot*L+a+1,a+1<L,other=-2);run=0.
    else:x=tl.load(Path+r*D+STEP-1);run=tl.load(Follow+r*16+i)
    v=tl.load(Text+slot*L+p+STEP,(p>=0)&(p+STEP<=a)&(p+STEP<L),other=-1)
    tl.store(Follow+r*16+i,tl.where((v==x)&(x>=0),run+1.,0.))
