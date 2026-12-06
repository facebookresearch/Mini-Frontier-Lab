"""Backpropagate a group's winning score without a dense FP32 router adjoint."""
from functools import partial
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard
import jax_triton as jt
import triton
import triton.language as tl

MODE = 2


@triton.jit
def _dx(W, I, G, O, T:tl.constexpr,D:tl.constexpr,K:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0,R)
    col = tl.program_id(1) * C + tl.arange(0,C)
    ok=(row[:,None]<T)&(col[None,:]<D)
    z=tl.full((R,C),0,tl.float32)
    for s in tl.static_range(K):
        ix=tl.load(I+row*K+s,row<T,0)
        ds=tl.load(G+row*K+s,row<T,0.).to(tl.float32)
        w=tl.load(W+ix[:,None]*D+col[None,:],ok,0.).to(tl.float32)
        z=tl.fma(w,ds[:,None],z)
    tl.store(O+row[:,None]*D+col[None,:],z,ok)


def direct(w, ids, cot):
    t,k=ids.shape;d=w.shape[0]
    if jax.default_backend()!='gpu':
        return (w.T[ids].astype(jnp.float32)*cot[...,None]).sum(axis=1).astype(w.dtype)
    return jt.triton_call(w.T,ids,cot,kernel=_dx,out_shape=jax.ShapeDtypeStruct((t,d),w.dtype),
                          grid=(triton.cdiv(t,8),triton.cdiv(d,128)),T=t,D=d,K=k,R=8,C=128,
                          num_warps=4,name='selected_router_input_grad')


@partial(jax.custom_vjp,nondiff_argnums=(4,))
def local(x,w,ids,values,mode):
    return values


def _f(x,w,ids,values,mode):
    return values,(x,w,ids)


def _b(mode,res,cot):
    x,w,ids=res
    t=x.shape[0]; e=w.shape[1]
    pos=(jnp.arange(t)[:,None],ids)
    def scatter(v):
        return jnp.zeros((t,e),dtype=x.dtype).at[pos].set(v.astype(x.dtype),unique_indices=True)
    hi=cot.astype(x.dtype)
    dz=scatter(hi)
    dx=direct(w,ids,cot) if mode>=2 else jnp.matmul(dz,w.T,preferred_element_type=jnp.float32).astype(x.dtype)
    dw=jnp.matmul(x.T,dz,preferred_element_type=jnp.float32)
    if mode==3:
        dw=dw+jnp.matmul(x.T,scatter(cot-hi.astype(cot.dtype)),preferred_element_type=jnp.float32)
    return dx,dw.astype(w.dtype),None,None


local.defvjp(_f,_b)


def selected(x,w,ids,values):
    rows=P(('replica_dcn','data','expert'),None)
    fn=jax.shard_map(partial(local,mode=MODE),mesh=get_abstract_mesh(),
                     in_specs=(rows,P(),rows,rows),out_specs=rows,check_vma=False)
    return fn(reshard(x,rows),reshard(w,P()),reshard(ids,rows),reshard(jax.lax.stop_gradient(values),rows))
