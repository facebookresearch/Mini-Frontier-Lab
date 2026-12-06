"""One vote per token on an expert owner: the permutation is exactly invertible.

The matrix products produce rows in sorted expert order. Combining the votes thus
needs only a permutation and a scalar multiplication. Neither pass needs atomics.
"""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


@triton.jit
def _forward(Y, ORDER, W, OUT, SAVED, T:tl.constexpr, D:tl.constexpr,M:tl.constexpr,K:tl.constexpr,STORE:tl.constexpr):
    r=tl.program_id(0)*M+tl.arange(0,M);c=tl.arange(0,K)
    t=tl.load(ORDER+r,r<T,0)
    val=tl.load(Y+r[:,None]*D+c[None,:],(r[:,None]<T)&(c[None,:]<D),0.).to(tl.float32)
    w=tl.load(W+t,r<T,0.).to(tl.float32)
    tl.store(OUT+t[:,None]*D+c[None,:],val*w[:,None],(r[:,None]<T)&(c[None,:]<D))
    if STORE:
        tl.store(SAVED+r[:,None]*D+c[None,:],tl.minimum(tl.maximum(8.*val,-448.),448.),(r[:,None]<T)&(c[None,:]<D))


@triton.jit
def _plain(Y,ORDER,W,OUT,T:tl.constexpr,D:tl.constexpr,M:tl.constexpr,K:tl.constexpr):
    _forward(Y,ORDER,W,OUT,Y,T,D,M,K,False)


@triton.jit
def _save(Y,ORDER,W,OUT,SAVED,T:tl.constexpr,D:tl.constexpr,M:tl.constexpr,K:tl.constexpr):
    _forward(Y,ORDER,W,OUT,SAVED,T,D,M,K,True)


@triton.jit
def _back(SAVED,ORDER,W,DO,DY,DW,T:tl.constexpr,D:tl.constexpr,M:tl.constexpr,K:tl.constexpr):
    r=tl.program_id(0)*M+tl.arange(0,M);c=tl.arange(0,K)
    t=tl.load(ORDER+r,r<T,0)
    valid=(r[:,None]<T)&(c[None,:]<D)
    y=tl.load(SAVED+r[:,None]*D+c[None,:],valid,0.).to(tl.float32)*.125
    g=tl.load(DO+t[:,None]*D+c[None,:],valid,0.).to(tl.float32)
    w=tl.load(W+t,r<T,0.).to(tl.float32)
    tl.store(DY+r[:,None]*D+c[None,:],g*w[:,None],valid)
    tl.store(DW+t,tl.sum(g*y,1),r<T)


def _kw(x):
    t,d=x.shape
    return dict(grid=(triton.cdiv(t,8),),T=t,D=d,M=8,K=triton.next_power_of_2(d),num_warps=4)


@jax.custom_vjp
def combine(y,order,w):
    return jt.triton_call(y,order,w,kernel=_plain,out_shape=jax.ShapeDtypeStruct(y.shape,y.dtype),
                          name="owned_expert_combine",**_kw(y))


def _f(y,order,w):
    z,s=jt.triton_call(y,order,w,kernel=_save,out_shape=(jax.ShapeDtypeStruct(y.shape,y.dtype),
                       jax.ShapeDtypeStruct(y.shape,jnp.float8_e4m3fn)),name="owned_expert_combine_saved",**_kw(y))
    return z,(s,order,w)


def _b(res,dy):
    s,order,w=res
    dx,dw=jt.triton_call(s,order,w,dy,kernel=_back,out_shape=(jax.ShapeDtypeStruct(dy.shape,dy.dtype),
                         jax.ShapeDtypeStruct(w.shape,w.dtype)),name="owned_expert_combine_grad",**_kw(dy))
    return dx,None,dw


combine.defvjp(_f,_b)
