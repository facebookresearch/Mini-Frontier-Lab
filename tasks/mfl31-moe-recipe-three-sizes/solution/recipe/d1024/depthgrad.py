"""Tile several token rows and return each depth residual's own cotangent directly."""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


@triton.jit
def _value(A,B,C,D,E,F,G,index:tl.constexpr,off,valid):
    if index==0:v=tl.load(A+off,valid,0.)
    elif index==1:v=tl.load(B+off,valid,0.)
    elif index==2:v=tl.load(C+off,valid,0.)
    elif index==3:v=tl.load(D+off,valid,0.)
    elif index==4:v=tl.load(E+off,valid,0.)
    elif index==5:v=tl.load(F+off,valid,0.)
    else:v=tl.load(G+off,valid,0.)
    return v.to(tl.float32)


@triton.jit
def _emit(A,B,C,D,E,F,G,index:tl.constexpr,off,val,ok):
    if index==0:tl.store(A+off,val,ok)
    elif index==1:tl.store(B+off,val,ok)
    elif index==2:tl.store(C+off,val,ok)
    elif index==3:tl.store(D+off,val,ok)
    elif index==4:tl.store(E+off,val,ok)
    elif index==5:tl.store(F+off,val,ok)
    else:tl.store(G+off,val,ok)


@triton.jit
def _grad(A,B,C,D,E,F,G,Q,ST,DY,GA,GB,GC,GD,GE,GF,GG,DQ,T:tl.constexpr,W:tl.constexpr,
          N:tl.constexpr,R:tl.constexpr,K:tl.constexpr):
    p=tl.program_id(0)
    r=p*R+tl.arange(0,R);d=tl.arange(0,K);ii=tl.arange(0,8)
    off=r[:,None]*W+d[None,:]
    valid=(r[:,None]<T)&(d[None,:]<W)
    q=tl.load(Q+d,d<W,0.).to(tl.float32)
    dy=tl.load(DY+off,valid,0.).to(tl.float32)
    wgt=tl.load(ST+(r[:,None]*8+ii[None,:])*3,r[:,None]<T,0.).to(tl.float32)
    dots=tl.full((R,8),0.,tl.float32)
    for i in tl.static_range(N):
        x=_value(A,B,C,D,E,F,G,i,off,valid)
        dot=tl.sum(x*dy,axis=1)
        dots=tl.where(ii[None,:]==i,dot[:,None],dots)
    ds=wgt*(dots-tl.sum(wgt*dots,axis=1)[:,None]/N)
    dq=tl.full((R,K),0.,tl.float32)
    for i in tl.static_range(N):
        x=_value(A,B,C,D,E,F,G,i,off,valid)
        w=tl.sum(tl.where(ii[None,:]==i,wgt,0.),axis=1)
        a=tl.sum(tl.where(ii[None,:]==i,ds,0.),axis=1)
        inv=tl.load(ST+(r*8+i)*3+1,r<T,0.)
        score=tl.load(ST+(r*8+i)*3+2,r<T,0.)
        qc=(W**-.5)*inv*a
        dx=w[:,None]*dy+qc[:,None]*q[None,:]-(a*score*inv*inv/W)[:,None]*x
        dq+=x*qc[:,None]
        _emit(GA,GB,GC,GD,GE,GF,GG,i,off,dx,valid)
    tl.store(DQ+p*W+d,tl.sum(dq,axis=0),d<W)


def run(cands,q,stats,dy,rows=4):
    n=stats.shape[0];w=q.shape[0];count=len(cands)
    ptrs=cands+(cands[0],)*(7-count)
    full=jax.ShapeDtypeStruct(dy.shape,dy.dtype);dummy=jax.ShapeDtypeStruct((1,),dy.dtype)
    partial=jax.ShapeDtypeStruct((triton.cdiv(n,rows),w),jnp.float32)
    z=jt.triton_call(*ptrs,q,stats,dy,kernel=_grad,grid=(triton.cdiv(n,rows),),
        out_shape=(full,)*count+(dummy,)*(7-count)+(partial,),T=n,W=w,N=count,R=rows,
        K=triton.next_power_of_2(w),num_warps=4,name='tiled_residual_depth_grad')
    return tuple(z[:count]),z[-1].sum(axis=0).astype(q.dtype)
