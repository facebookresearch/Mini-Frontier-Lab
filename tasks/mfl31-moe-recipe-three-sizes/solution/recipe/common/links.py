"""Read the contextual values following lexical matches in an attention layer's existing V cache."""
import functools

import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard

TAPS = 4


def addresses(first, second, order_valid, second_valid):
    """Arguments [..., orders] contain the positions where a matched suffix *ends*."""
    one = jnp.where(order_valid[..., 0], first[..., 0] + 1, -1)
    two = jnp.where(second_valid[..., 0], second[..., 0] + 1, -1)
    longer = jnp.full_like(one, -1)
    for c in range(1, first.shape[-1]):
        longer = jnp.where(order_valid[..., c], first[..., c] + 1, longer)
    best = jnp.where(longer >= 0, longer, one)
    return jnp.stack((one, two, longer, jnp.where(best >= 0, best + 1, -1)), axis=-1)


def coefficients(raw):
    raw = raw.reshape(*raw.shape[:-1], -1, TAPS)
    return jnp.tanh(raw.astype(jnp.float32) + jnp.array([.12, .04, .12, .04], jnp.float32)).astype(raw.dtype)


@triton.jit
def _read(V, GATE, I, POS, DO, OUT, DG, DV, T:tl.constexpr, S:tl.constexpr, H:tl.constexpr,
          K:tl.constexpr, D:tl.constexpr, W:tl.constexpr, M:tl.constexpr, A:tl.constexpr, BWD:tl.constexpr):
    b, k = tl.program_id(2), tl.program_id(1)
    t = tl.program_id(0)*M + tl.arange(0,M)
    a = tl.arange(0,A); d = tl.arange(0,D)
    h = k*(H//K)+a
    gm = (t[:,None] < T) & (a[None,:] < H//K)
    go = ((b*T+t[:,None])*H+h[None,:])*4
    off = ((b*T+t[:,None,None])*H+h[None,:,None])*D+d[None,None,:]
    now = tl.load(POS) + t
    if BWD:
        dy = tl.load(DO+off,gm[:,:,None],0.).to(tl.float32)
    else:
        y = tl.full((M,A,D),0.,tl.float32)
    for i in tl.static_range(4):
        j = tl.load(I+(b*T+t)*4+i,t<T,-1)
        valid = (t<T) & (j>=0) & (j<=now) & (j>now-W)
        vp = ((b*S+(tl.maximum(0,j)%S))[:,None]*K+k)*D+d[None,:]
        value = tl.load(V+vp,valid[:,None],0.).to(tl.float32)
        w = tl.load(GATE+go+i,gm,0.).to(tl.float32)
        if BWD:
            dw = tl.sum(dy*value[:,None,:],2)
            tl.store(DG+go+i,dw,gm)
            dx = tl.sum(dy*w[:,:,None],1)
            tl.atomic_add(DV+vp,dx,valid[:,None],sem='relaxed')
        else:
            y = y+w[:,:,None]*value[:,None,:]
    if not BWD:
        tl.store(OUT+off,y,gm[:,:,None])


def _kwargs(v,g,w):
    b,s,k,d=v.shape; t,h=g.shape[1:3]; m=min(8,triton.next_power_of_2(t))
    return dict(grid=(triton.cdiv(t,m),k,b), T=t, S=s, H=h, K=k, D=d, W=w, M=m,
                A=triton.next_power_of_2(h//k), num_warps=4)


def _run(v,g,idx,pos,w):
    out=jax.ShapeDtypeStruct((*g.shape[:-1],v.shape[-1]),g.dtype)
    return jt.triton_call(v,g,idx,pos,g,kernel=_read_forward,out_shape=out,name='lexical_value_read',**_kwargs(v,g,w))


@triton.jit
def _read_forward(V,G,I,POS,DO,OUT,T:tl.constexpr,S:tl.constexpr,H:tl.constexpr,K:tl.constexpr,D:tl.constexpr,
                  W:tl.constexpr,M:tl.constexpr,A:tl.constexpr):
    _read(V,G,I,POS,DO,OUT,G,V,T,S,H,K,D,W,M,A,False)


@triton.jit
def _read_backward(V,G,I,POS,DO,DG,DV,T:tl.constexpr,S:tl.constexpr,H:tl.constexpr,K:tl.constexpr,D:tl.constexpr,
                   W:tl.constexpr,M:tl.constexpr,A:tl.constexpr):
    _read(V,G,I,POS,DO,DO,DG,DV,T,S,H,K,D,W,M,A,True)


@functools.partial(jax.custom_vjp,nondiff_argnums=(4,))
def read(v,g,idx,pos,window):
    return _run(v,g,idx,pos,window)


def _fwd(v,g,idx,pos,window):
    return _run(v,g,idx,pos,window),(v,g,idx,pos)


def _bwd(window,res,dy):
    v,g,idx,pos=res
    dg,dv=jt.triton_call(v,g,idx,pos,dy,kernel=_read_backward,
                        out_shape=(jax.ShapeDtypeStruct(g.shape,g.dtype),jax.ShapeDtypeStruct(v.shape,jnp.float32)),
                        zeroed_outputs=(1,),name='lexical_value_grad',**_kwargs(v,g,window))
    return dv.astype(v.dtype),dg,None,None


read.defvjp(_fwd,_bwd)


def train_read(v,raw,idx,window):
    rows=P(('replica_dcn','data','expert'))
    return jax.shard_map(lambda value,g,ix:read(value,coefficients(g),ix,jnp.int32(0),window),
                         mesh=get_abstract_mesh(),in_specs=(rows,rows,rows),out_specs=rows,check_vma=False)(
                             reshard(v,rows),reshard(raw,rows),reshard(idx,rows))


def evaluate(v,raw,idx,pos,window):
    g=coefficients(raw)
    if raw.dtype==jnp.float64:
        g=jnp.tanh(raw.reshape(*raw.shape[:-1],-1,TAPS)+jnp.array([.12,.04,.12,.04],raw.dtype))
    if jax.default_backend()=='gpu':
        return read(v,g,idx,pos,window)
    now=pos+jnp.arange(g.shape[1])
    ok=(idx>=0)&(idx<=now[None,:,None])&(idx>now[None,:,None]-window)
    z=jnp.zeros((*g.shape[:-1],v.shape[-1]),g.dtype)
    for c in range(TAPS):
        value=v[jnp.arange(v.shape[0])[:,None],jnp.maximum(idx[...,c],0)%v.shape[1]]
        value=jnp.repeat(value,g.shape[-2]//v.shape[-2],axis=-2).astype(jnp.float32)
        z+=value*jnp.where(ok[...,c,None],g[...,c],0)[...,None]
    return z
