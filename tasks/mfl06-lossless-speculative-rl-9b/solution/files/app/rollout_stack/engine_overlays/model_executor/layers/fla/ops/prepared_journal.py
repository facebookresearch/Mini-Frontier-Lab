# SPDX-License-Identifier: Apache-2.0
"""Rank-one speculative journal for the stock Qwen3.5 FP32 GDN recurrence.
Use the exact stock FMA and reduction order while assigning eight hardware
lanes per output value. A 32-value tile stores a single copy of each key."""
import torch
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout,SliceLayout

@gluon.jit
def _partial(a,b,NROW:gl.constexpr):
    aa=gl.reshape(a,(NROW,32,2,2));bb=gl.reshape(b,(NROW,32,2,2))
    ev,od=gl.split(aa);a0,a2=gl.split(ev);a1,a3=gl.split(od)
    ev,od=gl.split(bb);b0,b2=gl.split(ev);b1,b3=gl.split(od)
    # In stock CUDA each lane has four consecutive keys. The first pair
    # contracts as fma(x0,y0,x1*y1), then x2, then x3. Preserve these
    # contractions explicitly so the layout may distribute the 32 lane
    # accumulators differently without changing a bit of the dot product.
    return gl.fma(a3,b3,gl.fma(a2,b2,gl.fma(a0,b0,a1*b1)))

@gluon.jit
def _reduce(v,NROW:gl.constexpr,LANES:gl.constexpr):
    if LANES<32:v=gl.sum(gl.reshape(v,(NROW,2,16)),1)
    if LANES<16:v=gl.sum(gl.reshape(v,(NROW,2,8)),1)
    if LANES<8:v=gl.sum(gl.reshape(v,(NROW,2,4)),1)
    if LANES<4:v=gl.sum(gl.reshape(v,(NROW,2,2)),1)
    if LANES<2:v=gl.sum(gl.reshape(v,(NROW,2,1)),1)
    return gl.sum(v,1)

@gluon.jit
def _canonical(a,b,BV:gl.constexpr,LANES:gl.constexpr,Layout:gl.constexpr):
    full=gl.where(gl.full((BV,128),True,gl.int1,layout=Layout),b[None,:],0.)
    c=_partial(a,full,BV)
    return gl.convert_layout(_reduce(c,BV,LANES),gl.constexpr(SliceLayout(1,Layout)))

@gluon.jit
def _square(x,LANES:gl.constexpr):
    c=_partial(x[None,:],x[None,:],1)
    return gl.sum(_reduce(c,1,LANES),0)


@gluon.jit
def _prepare(Q,K,A,B,ALog,Bias,P,SQ:gl.constexpr,SK:gl.constexpr,H:gl.constexpr,STR:gl.constexpr,KL:gl.constexpr,VL:gl.constexpr):
    t=gl.program_id(0); h=gl.program_id(1)
    i=gl.arange(0,128,layout=gl.constexpr(SliceLayout(0,KL)))
    q=gl.load(Q+t*SQ+h*128+i).to(gl.float32)
    k=gl.load(K+t*SK+h*128+i).to(gl.float32)
    q=q/gl.sqrt(_square(q,32)+1.e-6)*(128**-.5)
    k=k/gl.sqrt(_square(k,32)+1.e-6)
    dest=P+(t*H+h)*STR
    gl.store(dest+i,q);gl.store(dest+128+i,k)
    j=gl.arange(0,2,layout=VL)
    hh=h*2+j
    x=gl.load(A+t*H*2+hh).to(gl.float32)+gl.load(Bias+hh).to(gl.float32)
    a=gl.load(ALog+hh).to(gl.float32)
    b=gl.load(B+t*H*2+hh).to(gl.float32)
    soft=gl.where(x<=20.,gl.log(1.+gl.exp(x)),x)
    decay=gl.exp(-gl.exp(a)*soft)
    beta=(1./(1.+gl.exp(-b))).to(B.dtype.element_ty).to(gl.float32)
    gl.store(dest+256+j,decay);gl.store(dest+258+j,beta)

@gluon.jit
def _prepared_v(P,Value,Out,S,J,Starts,Slots,Acc,SQ:gl.constexpr,SK:gl.constexpr,SV:gl.constexpr,
       RS:gl.constexpr,SS:gl.constexpr,JS:gl.constexpr,H:gl.constexpr,HV:gl.constexpr,K:gl.constexpr,V:gl.constexpr,
       D:gl.constexpr,E:gl.constexpr,BV:gl.constexpr,Layout:gl.constexpr,LANES:gl.constexpr):
    part=gl.program_id(0);nh=gl.program_id(1);r=nh//HV;h=nh%HV;kh=h//(HV//H)
    st=gl.load(Starts+r);end=gl.load(Starts+r+1);p=gl.load(Slots+r*RS).to(gl.int64)
    if st==end or p<0:return
    k=gl.arange(0,K,layout=gl.constexpr(SliceLayout(0,Layout)))
    y=gl.arange(0,BV,layout=gl.constexpr(SliceLayout(1,Layout)))
    v=part*BV+y
    sp=S+p*SS+h*V*K+v[:,None]*K+k[None,:]
    hp=gl.load(sp)
    jp=J+p*JS+(h*(V//BV)+part)*D*E
    num=gl.load(Acc+r)-1
    for j in range(num):
        saved=jp+j*E;k0=gl.load(saved+k);delta=gl.load(saved+K+y);g=gl.load(saved+K+BV)
        hp=gl.fma(delta[:,None],k0[None,:],hp*g)
    for t in range(st,end):
        pp=P+(t*H+kh)*SQ
        q=gl.load(pp+k);k0=gl.load(pp+K+k)
        value=gl.load(Value+t*SV+h*V+v).to(gl.float32)
        beta=gl.load(pp+258+h%2);g=gl.load(pp+256+h%2)
        hp*=g
        proj=_canonical(hp,k0,BV,LANES,Layout)
        delta=(value-proj)*beta
        hp=gl.fma(delta[:,None],k0[None,:],hp)
        o=_canonical(hp,q,BV,LANES,Layout)
        gl.store(Out+(t*HV+h)*V+v,o)
        if t==st:gl.store(sp,hp)
        else:
            saved=jp+(t-st-1)*E
            gl.store(saved+k,k0);gl.store(saved+K+y,delta);gl.store(saved+K+BV,g)


def prepare(q,k,a,b,alog,bias):
    n,h,_=k.shape[1:];stride=264
    p=torch.empty((n,h,stride),dtype=torch.float32,device=q.device)
    kl=BlockedLayout([1,4],[1,32],[1,1],[1,0])
    vl=BlockedLayout([1],[32],[1],[0])
    _prepare[(n,h)](q,k,a,b,alog,bias,p,q.stride(1),k.stride(1),h,stride,kl,vl,num_warps=1)
    return p

def run(q,k,v,a,b,alog,bias,out,state,journal,starts,slots,accepted):
    p=prepare(q,k,a,b,alog,bias)
    return apply(p,v,out,state,journal,starts,slots,accepted)

def apply(p,v,out,state,journal,starts,slots,accepted):
    H=16;K=128;HV,V=v.shape[-2:];bv=32
    layout=BlockedLayout([1,4],[4,8],[2,1],[1,0])
    _prepared_v[(V//bv,(len(starts)-1)*HV)](p,v,out,state,journal,starts,slots,accepted,
             p.stride(1),0,v.stride(1),slots.stride(0),state.stride(0),journal.stride(0),H,HV,K,V,
             journal.shape[-2],journal.shape[-1],bv,layout,8,num_warps=2)
    return out
