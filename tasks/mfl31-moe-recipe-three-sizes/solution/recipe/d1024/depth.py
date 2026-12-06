"""Depth attention over residual blocks without stacking their activation tensors."""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from jax.sharding import PartitionSpec as P,get_abstract_mesh,reshard


@triton.jit
def _read(A,B,C,D,E,F,G,index:tl.constexpr,off,mask):
    if index==0:
        x=tl.load(A+off,mask,0.)
    elif index==1:
        x=tl.load(B+off,mask,0.)
    elif index==2:
        x=tl.load(C+off,mask,0.)
    elif index==3:
        x=tl.load(D+off,mask,0.)
    elif index==4:
        x=tl.load(E+off,mask,0.)
    elif index==5:
        x=tl.load(F+off,mask,0.)
    else:
        x=tl.load(G+off,mask,0.)
    return x.to(tl.float32)


@triton.jit
def _forward(A,B,C,D,E,F,G,Q,OUT,ST,W:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,BLOCK);ii=tl.arange(0,8)
    off=row*W+d
    q=tl.load(Q+d,d<W,0.).to(tl.float32)
    scores=tl.full((8,),-1.e20,tl.float32)
    for i in tl.static_range(N):
        x=_read(A,B,C,D,E,F,G,i,off,d<W)
        inv=tl.rsqrt(tl.sum(x*x,0)/W+1.e-6)
        s=tl.sum(x*q,0)*(inv*(W**-0.5))
        tl.store(ST+(row*8+i)*3+1,inv)
        tl.store(ST+(row*8+i)*3+2,s)
        scores=tl.where(ii==i,s,scores)
    exp=tl.exp(scores-tl.max(scores,0))
    weight=exp*(N/tl.sum(exp,0))
    tl.store(ST+(row*8+ii)*3,weight)
    y=tl.full((BLOCK,),0,tl.float32)
    for i in tl.static_range(N):
        x=_read(A,B,C,D,E,F,G,i,off,d<W)
        w=tl.sum(tl.where(ii==i,weight,0.),0)
        y+=w*x
    tl.store(OUT+off,y,d<W)


@triton.jit
def _back(A,B,C,D,E,F,G,Q,ST,DY,DX,DQ,T:tl.constexpr,W:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,BLOCK);ii=tl.arange(0,8)
    off=row*W+d
    q=tl.load(Q+d,d<W,0.).to(tl.float32)
    dy=tl.load(DY+off,d<W,0.).to(tl.float32)
    weights=tl.load(ST+(row*8+ii)*3)
    dot=tl.full((8,),0,tl.float32)
    for i in tl.static_range(N):
        x=_read(A,B,C,D,E,F,G,i,off,d<W)
        dot=tl.where(ii==i,tl.sum(x*dy,0),dot)
    ds=weights*(dot-tl.sum(weights*dot,0)/N)
    dq=tl.full((BLOCK,),0,tl.float32)
    for i in tl.static_range(N):
        x=_read(A,B,C,D,E,F,G,i,off,d<W)
        a=tl.sum(tl.where(ii==i,ds,0.),0)
        inv=tl.load(ST+(row*8+i)*3+1)
        score=tl.load(ST+(row*8+i)*3+2)
        w=tl.sum(tl.where(ii==i,weights,0.),0)
        qcoef=(W**-0.5)*inv*a
        dx=w*dy+qcoef*q-(a*score*inv*inv/W)*x
        dq+=x*qcoef
        tl.store(DX+i*T*W+off,dx,d<W)
    tl.store(DQ+off,dq,d<W)


def _fwd(cands,query):
    shape=cands[0].shape
    count=len(cands); width=shape[-1]; n=cands[0].size//width
    ptrs=cands+(cands[0],)*(7-count)
    ys=jax.ShapeDtypeStruct(shape,cands[0].dtype)
    st=jax.ShapeDtypeStruct((n,8,3),jnp.float32)
    y,stats=jt.triton_call(*ptrs,query,kernel=_forward,out_shape=(ys,st),grid=(n,),
                           W=width,N=count,BLOCK=triton.next_power_of_2(width),num_warps=4,
                           name='residual_block_attention')
    return y,(cands,query,stats)

@jax.custom_vjp
def _mix(cands,query):
    return _fwd(cands,query)[0]

def _bwd(res,dy):
    cands,q,st=res
    if q.shape[0]==1024:
        from .depthgrad import run
        return run(cands,q,st,dy,rows=4)
    n=st.shape[0];count=len(cands);w=q.shape[0]
    ptrs=cands+(cands[0],)*(7-count)
    dx,dq=jt.triton_call(*ptrs,q,st,dy,kernel=_back,grid=(n,),
                         out_shape=(jax.ShapeDtypeStruct((count,*dy.shape),dy.dtype),jax.ShapeDtypeStruct((n,w),jnp.float32)),
                         T=n,W=w,N=count,BLOCK=triton.next_power_of_2(w),num_warps=4,name='residual_depth_grad')
    return tuple(dx[i] for i in range(count)),dq.sum(axis=0).astype(q.dtype)
_mix.defvjp(_fwd,_bwd)


def mix(candidates,q,axes):
    r=P(axes)
    return jax.shard_map(_mix,mesh=get_abstract_mesh(),in_specs=(tuple(r for _ in candidates),P()),out_specs=r,
                         check_vma=False)(candidates,reshard(q,P()))
