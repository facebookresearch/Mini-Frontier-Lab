# SPDX-License-Identifier: Apache-2.0
"""Round private weight groups, optionally using a locally fitted activation metric."""
import torch
from vllm.triton_utils import tl,triton
from triton.language.extra.cuda import libdevice

@triton.jit
def _code(x,inv,LO:tl.constexpr,HI:tl.constexpr):
    return tl.maximum(LO,tl.minimum(HI,libdevice.rint(x*inv)))
@triton.jit
def _round_weight(W,Q,Sc,Metric,Hat,N:tl.constexpr,K:tl.constexpr,G:tl.constexpr,NB:tl.constexpr,B:tl.constexpr,
                  HESS:tl.constexpr,MSE:tl.constexpr,RECONSTRUCT:tl.constexpr):
    g=tl.program_id(0);n=tl.program_id(1)*B+tl.arange(0,B);i=tl.arange(0,G)
    x=tl.load(W+n[:,None]*K+g*G+i[None,:],n[:,None]<N,other=0.).to(tl.float32)
    hi:tl.constexpr=2**(NB-1)-1;lo:tl.constexpr=-(2**(NB-1))
    mx=tl.maximum(tl.maximum(tl.max(x,1)/hi,tl.min(x,1)/lo),1.e-16)
    scale=mx.to(tl.bfloat16).to(tl.float32)
    if MSE:
        # Try a small clipping grid. Rows with an isolated outlier and rows
        # with several similarly sized entries retain independent scales.
        diag=tl.load(Metric+g*G*(G+1)+G*G+i).to(tl.float32) if HESS else tl.full((G,),1.,tl.float32)
        best=tl.full((B,),3.4e38,tl.float32)
        for j in tl.static_range(11):
            test=(mx*(1.01-.023*j)).to(tl.bfloat16).to(tl.float32)
            trial=_code(x,1./test[:,None],lo,hi)*test[:,None]-x
            err=tl.sum(trial*trial*diag[None,:],1)
            scale=tl.where(err<best,test,scale);best=tl.minimum(best,err)
    inv=1./scale[:,None];q=_code(x,inv,lo,hi)
    if HESS:
        y=x;tile=Metric+g*G*(G+1)
        for j in range(G):
            bit=_code(y,inv,lo,hi)
            q=tl.where(i[None,:]==j,bit,q)
            delta=tl.sum(tl.where(i[None,:]==j,y-bit*scale[:,None],0.),1)
            coef=tl.load(tile+j*G+i).to(tl.float32)
            y-=delta[:,None]*coef[None,:]
    if RECONSTRUCT:tl.store(Hat+n[:,None]*K+g*G+i[None,:],q*scale[:,None],n[:,None]<N)
    else:
        pf:tl.constexpr=32//NB
        pos=q.to(tl.int32)-lo
        packed=tl.sum(tl.reshape(pos<<(NB*(i[None,:]%pf)),(B,G//pf,pf)),2)
        tl.store(Q+(g*(G//pf)+tl.arange(0,G//pf)[None,:])*N+n[:,None],packed,n[:,None]<N)
        tl.store(Sc+g*N+n,scale,n<N)

def transform(w,metric,mse=True,bits=4,q=None,sc=None):
    n,k=w.shape;g=64;B=8
    hat=torch.empty_like(w) if q is None else w
    z=w if q is None else q;s=w if sc is None else sc
    _round_weight[(k//g,triton.cdiv(n,B))](w,z,s,metric if metric is not None else w,hat,n,k,g,bits,B,metric is not None,mse,q is None,num_warps=4,enable_fp_fusion=False)
    return hat

