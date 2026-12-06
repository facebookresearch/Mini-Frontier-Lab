# SPDX-License-Identifier: Apache-2.0
"""Parallel speculative convolution. One CTA owns a (request, channel
group); warps cover token rows in parallel. Read all old state before
the sliding window update. The value and key reduction is unchanged."""
import torch
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout,SliceLayout
from .prepared_journal import _partial,_reduce,apply
@gluon.jit
def _vec(X,W,Bias,State,Slots,Take,Starts,A,B,ALog,Dt,P,Value,
         XS:gl.constexpr,WS:gl.constexpr,WC:gl.constexpr,SS:gl.constexpr,SC:gl.constexpr,ST:gl.constexpr,
         SR:gl.constexpr,STR:gl.constexpr,BIAS:gl.constexpr,M:gl.constexpr,Lay:gl.constexpr,RAW:gl.constexpr):
    r=gl.program_id(0);group=gl.program_id(1);slot=gl.load(Slots+r*SR).to(gl.int64)
    st=gl.load(Starts+r);end=gl.load(Starts+r+1)
    if st==end or slot<0:return
    i=gl.arange(0,128,layout=gl.constexpr(SliceLayout(0,Lay)))
    j=gl.arange(0,2,layout=gl.constexpr(SliceLayout(0,Lay)))
    t=gl.arange(0,M,layout=gl.constexpr(SliceLayout(1,Lay)));valid=t<end-st;h=group%16
    c=group*128+i;base=State+slot*SS+c*SC;offset=gl.load(Take+r)-1
    p0=gl.load(base+offset*ST);p1=gl.load(base+(offset+1)*ST);p2=gl.load(base+(offset+2)*ST)
    at=(st+t)[:,None]*XS+c[None,:];mx=valid[:,None]
    a0=gl.load(X+at,mx,other=0.);w=W+c*WS
    bias=gl.load(Bias+c).to(gl.float32) if BIAS else gl.full((128,),0.,gl.float32,layout=gl.constexpr(SliceLayout(0,Lay)))
    z3=gl.load(X+at-3*XS,mx&(t[:,None]>=3),other=0.)
    z3=gl.where(t[:,None]<3,gl.where(t[:,None]==0,p0[None,:],gl.where(t[:,None]==1,p1[None,:],p2[None,:])),z3)
    z2=gl.load(X+at-2*XS,mx&(t[:,None]>=2),other=0.)
    z2=gl.where(t[:,None]<2,gl.where(t[:,None]==0,p1[None,:],p2[None,:]),z2)
    z1=gl.load(X+at-XS,mx&(t[:,None]>=1),other=0.)
    z1=gl.where(t[:,None]==0,p2[None,:],z1)
    u=(((bias[None,:]+(z3*gl.load(w)[None,:]).to(gl.float32))+(z2*gl.load(w+WC)[None,:]).to(gl.float32))+
          (z1*gl.load(w+2*WC)[None,:]).to(gl.float32))+(a0*gl.load(w+3*WC)[None,:]).to(gl.float32)
    y=(u/(1.+gl.exp(-u))).to(gl.bfloat16)
    gl.thread_barrier()
    gl.store(base,p1);gl.store(base+ST,p2)
    gl.store(base[None,:]+(t+2)[:,None]*ST,a0,mx)
    if RAW:gl.store(X+at,y,mx)
    pp=P+((st+t)*16+h)*STR
    if group<32:
        v=y.to(gl.float32);ss=_reduce(_partial(v,v,M),M,32)
        ss=gl.convert_layout(ss,gl.constexpr(SliceLayout(1,Lay)))
        v=v/gl.sqrt(ss[:,None]+1.e-6)
        if group<16:
            gl.store(pp[:,None]+i[None,:],v*(128**-.5),mx)
            hh=h*2+j
            av=gl.load(A+(st+t)[:,None]*32+hh[None,:],mx,other=0.).to(gl.float32)+gl.load(Dt+hh)[None,:].to(gl.float32)
            bv=gl.load(B+(st+t)[:,None]*32+hh[None,:],mx,other=0.).to(gl.float32)
            sf=gl.where(av<=20.,gl.log(1.+gl.exp(av)),av)
            gl.store(pp[:,None]+256+j[None,:],gl.exp(-gl.exp(gl.load(ALog+hh).to(gl.float32))[None,:]*sf),mx)
            gl.store(pp[:,None]+258+j[None,:],(1./(1.+gl.exp(-bv))).to(B.dtype.element_ty).to(gl.float32),mx)
        else:gl.store(pp[:,None]+128+i[None,:],v,mx)
    else:gl.store(Value+((st+t)*32+group-32)[:,None]*128+i[None,:],y,mx)

def prepare(x,w,bias,conv,slots,accepted,starts,a,b,alog,dt,write_raw=False,query_width=0):
    n=x.shape[0];s=264;W=conv.shape[-1]-2;M=1<<(min(W,query_width or W)-1).bit_length()
    p=torch.empty((n,16,s),device=x.device,dtype=torch.float32);v=x.new_empty((1,n,32,128))
    nw=min(4,M);lay=BlockedLayout([1,4],[1,32],[nw,1],[1,0])
    _vec[(len(starts)-1,64)](x,w,bias if bias is not None else w,conv,slots,accepted,starts,a,b,alog,dt,p,v,
        x.stride(0),*w.stride(),*conv.stride(),slots.stride(0),s,bias is not None,M,lay,write_raw,num_warps=nw)
    return p,v

def run(x,w,bias,conv,slots,accepted,starts,a,b,alog,dt,out,ssm,journal,query_width=0):
    p,v=prepare(x,w,bias,conv,slots,accepted,starts,a,b,alog,dt,query_width=query_width)
    return apply(p,v,out,ssm,journal,starts,slots,accepted)
