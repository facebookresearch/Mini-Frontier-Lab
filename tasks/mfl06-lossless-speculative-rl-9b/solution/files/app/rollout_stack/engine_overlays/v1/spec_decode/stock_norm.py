# SPDX-License-Identifier: Apache-2.0
"""Normalization constants for the stock CUDA FP32 log_softmax.

For aligned rows of the Qwen vocabulary, torch 2.10's vectorized reduction
has 1024 lanes, ILP=4, a scalar tail, then two warp reductions. Preserve the
addition order and libdevice exp/log. The verifier can then evaluate stock
log probabilities only at the indices it needs.
"""
import torch
from vllm.triton_utils import triton, tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _rows(X):
    # Graphs bind the current logits buffer with one tiny kernel. Tensor
    # data and scratch stay on the same CUDA stream throughout verification.
    if X.dtype.element_ty==tl.int64:
        return tl.load(X).to(tl.pointer_type(tl.bfloat16))
    elif X.dtype.element_ty==tl.uint64:
        return tl.load(X).to(tl.pointer_type(tl.float32))
    else:
        return X
@triton.jit
def _max_tiles(X,Part,V:tl.constexpr,N:tl.constexpr,BL:tl.constexpr):
    X=_rows(X)
    r=tl.program_id(0);t=tl.program_id(1);i=t*BL+tl.arange(0,BL)
    tl.store(Part+r*N+t,tl.max(tl.load(X+r.to(tl.int64)*V+i,i<V,other=-float('inf')).to(tl.float32),0))

@triton.jit
def _max_row(Part,Max,N:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);i=tl.arange(0,BL)
    tl.store(Max+r,tl.max(tl.load(Part+r*N+i,i<N,other=-float('inf')),0))

@triton.jit
def _sums(X,Max,Sums,V:tl.constexpr,BL:tl.constexpr):
    X=_rows(X)
    r=tl.program_id(0);t=tl.program_id(1);lane=t*BL+tl.arange(0,BL);j=tl.arange(0,4)
    row=X+r.to(tl.int64)*V
    hi=tl.load(Max+r);s=tl.full((BL,),0.,tl.float32)
    for base in range(V//4096):
        x=tl.load(row+base*4096+4*lane[:,None]+j[None,:]).to(tl.float32)
        a,b=tl.split(libdevice.exp(x-hi).reshape(BL,2,2))
        x0,x2=tl.split(a);x1,x3=tl.split(b)
        s=(((s+x0)+x1)+x2)+x3
    for i in tl.static_range(triton.cdiv(V%4096,1024)):
        at=V//4096*4096+1024*i+lane
        x=tl.load(row+at,at<V,other=-float('inf')).to(tl.float32)
        s+=libdevice.exp(x-hi)
    tl.store(Sums+r*1024+lane,s)

@triton.jit
def _final(Sums,Logsum):
    r=tl.program_id(0);i=tl.arange(0,1024);j=tl.arange(0,32)
    a=tl.load(Sums+r*1024+i)
    for k in tl.static_range(5):
        a+=tl.gather(a,(i&(~31))|((i+(16>>k))&31),0)
    b=tl.gather(a,j*32,0)
    for k in tl.static_range(5):b+=tl.gather(b,(j+(16>>k))&31,0)
    total=tl.sum(tl.where(j==0,b,0.),0)
    tl.store(Logsum+3*r,libdevice.log(total))
    tl.store(Logsum+3*r+1,total)

@triton.jit
def _mass_tiles(X,M,Z,Parts,Mask,Outside,V:tl.constexpr,N:tl.constexpr,BL:tl.constexpr):
    X=_rows(X)
    r=tl.program_id(0);t=tl.program_id(1);i=t*BL+tl.arange(0,BL)
    x=tl.load(X+r.to(tl.int64)*V+i,i<V,other=-float('inf')).to(tl.float32)
    weight=tl.div_rn(libdevice.exp(x-tl.load(M+r)),tl.load(Z+3*r+1).to(tl.float32))
    w=weight.to(tl.float64)
    tl.store(Parts+r*N+t,tl.sum(w,0))
    on=tl.load(Mask+i,i<V,other=1)
    tl.store(Outside+r*N+t,tl.sum(tl.where(on,0.,w),0))

@triton.jit
def _mass_row(Parts,Z,Outside,Outrows,N:tl.constexpr,BL:tl.constexpr):
    r=tl.program_id(0);i=tl.arange(0,BL)
    total=tl.sum(tl.load(Parts+r*N+i,i<N,other=0.),0)
    tl.store(Z+3*r+2,total)
    tl.store(Outrows+r,tl.sum(tl.load(Outside+r*N+i,i<N,other=0.),0)/total)

def norm(x,mask,bl=32,shape=None):
    n,v=x.shape if shape is None else shape;tiles=triton.cdiv(v,2048)
    par=torch.empty((n,tiles),device=x.device,dtype=torch.float32);m=par.new_empty(n);log=torch.empty((n,3),device=x.device,dtype=torch.float64)
    sums=par.new_empty((n,1024))
    _max_tiles[(n,tiles)](x,par,v,tiles,2048)
    _max_row[(n,)](par,m,tiles,triton.next_power_of_2(tiles))
    _sums[(n,1024//bl)](x,m,sums,v,bl,num_warps=max(1,bl//32),enable_fp_fusion=False)
    _final[(n,)](sums,log)
    masses=torch.empty((n,tiles),device=x.device,dtype=torch.float64)
    outside=torch.empty_like(masses);outrows=outside.new_empty(n)
    _mass_tiles[(n,tiles)](x,m,log,masses,mask,outside,v,tiles,2048)
    _mass_row[(n,)](masses,log,outside,outrows,tiles,triton.next_power_of_2(tiles))
    return m,log,par,masses,outside,outrows
