"""Combine the vocabulary slices in fp64, then evaluate the per-occurrence
loss and its derivative in fp32. The same logits/softmax and model derivative
are used for both the clipped policy loss and token NLL."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def policy(lp,old,adv,lo:tl.constexpr,hi:tl.constexpr):
    old=tl.where(old==old,old,lp)
    ratio=libdevice.exp(lp-old)
    nc=-adv*ratio
    cc=-adv*tl.minimum(tl.maximum(ratio,lo),hi)
    # torch.maximum splits a tie between its two operands. At a clamp
    # endpoint clamp itself has derivative 1, including at both ends.
    active=(ratio>=lo)&(ratio<=hi)
    frac=tl.where(nc>cc,1.,tl.where(cc>nc,active.to(tl.float32),.5+.5*active.to(tl.float32)))
    return tl.maximum(nc,cc),nc*frac

@triton.jit
def nll(lp,old,adv,lo:tl.constexpr,hi:tl.constexpr):
    return -lp,tl.full(lp.shape,-1,tl.float32)

@triton.jit(do_not_specialize=['n'])
def _finish(Parts,Meta,Lp,Lse,Terms,Coef,n,W:tl.constexpr,PW:tl.constexpr,B:tl.constexpr,
            LOSS:tl.constexpr,ADJOINT:tl.constexpr,LO:tl.constexpr,HI:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);w=tl.arange(0,PW)
    p=2*(w[:,None]*n+i[None,:]);mask=(w[:,None]<W)&(i[None,:]<n)
    v=tl.load(Parts+p,mask,-float('inf')).to(tl.float64)
    ma=tl.max(v,0)
    l=(ma+libdevice.log(tl.sum(libdevice.exp(v-ma[None,:]),0))).to(tl.float32)
    lp=tl.sum(tl.load(Parts+p+1,mask,0.),0)-l
    tl.store(Lp+i,lp,i<n)
    if ADJOINT:
        old=tl.load(Meta+i*4+1,i<n,0.)
        adv=tl.load(Meta+i*4+2,i<n,0.)
        wt=tl.load(Meta+i*4+3,i<n,0.)
        term,der=LOSS(lp,old,adv,LO,HI)
        tl.store(Lse+i,l,i<n);tl.store(Coef+i,wt*der,i<n);tl.store(Terms+i,term,i<n)

def combine(parts,meta,lp,per,loss,low,high):
    w,n,_=parts.shape;train=loss is not None
    lse=torch.empty_like(lp) if train else lp
    coef=torch.empty_like(lp) if train else lp
    _finish[(triton.cdiv(n,128),)](parts,meta,lp,lse,per if train else lp,coef,n,W=w,PW=triton.next_power_of_2(w),
                              B=128,LOSS=loss if train else nll,ADJOINT=train,LO=low,HI=high,num_warps=4)
    return lse,coef

@triton.jit(do_not_specialize=['n'])
def _lse(X,Tgt,Out,n,V:tl.constexpr,BV:tl.constexpr):
    r=tl.program_id(0);c=tl.arange(0,BV);p=r.to(tl.int64)*V
    z=tl.load(X+p+c,c<V,-float('inf'))
    m=tl.max(z,0)
    e=tl.sum(tl.exp(z-m),0)
    tl.store(Out+2*r,m+tl.log(e))
    target=tl.load(Tgt+r).to(tl.int32)
    tl.store(Out+2*r+1,tl.load(X+p+target,(target>=0)&(target<V),0.))

def local(x,tgt):
    n,v=x.shape
    if v>65536:
        import fused
        return fused.lse_slice(x,tgt)
    out=x.new_empty(n,2)
    _lse[(n,)](x,tgt,out,n,V=v,BV=triton.next_power_of_2(v),num_warps=16)
    return out
