"""Matrix-wise sphere updates with a marginal second moment after orthogonalization."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard
from experiments.grug.fast_track import grugmuon_stacked as gm
from experiments.grug.fast_track.optimizer import _pin_sharding

is_none=lambda a:a is None


class PolarState(NamedTuple):
    buf:object
    moment:object


def axis(x):
    return -2 if x.shape[-1] >= x.shape[-2] else -1


def init(params):
    def buf(p):
        return None if p is None else jnp.zeros_like(p,dtype=jnp.bfloat16 if p.ndim==4 else jnp.float32)
    def moment(p):
        return None if p is None else jnp.mean(jnp.zeros_like(p),axis=axis(p),keepdims=True)
    return PolarState(jax.tree.map(buf,params,is_leaf=is_none),jax.tree.map(moment,params,is_leaf=is_none))


def directions(grads,state,params):
    def mom(m,g):
        return None if m is None else (.95*m.astype(jnp.float32)+g).astype(m.dtype)
    m=jax.tree.map(mom,state.buf,grads,is_leaf=is_none)

    def orth(m,g,p):
        if m is None: return None
        x=.95*m.astype(jnp.float32)+g
        if x.ndim==4:
            spec=P(None,("data","expert"),None,None)
            def local(a):
                flat=a.reshape(-1,*a.shape[-2:])
                out=gm._newtonschulz_batched_syrk(flat,5,1.e-8,"quintic")
                return out.reshape(a.shape)
            return jax.shard_map(local,mesh=get_abstract_mesh(),in_specs=spec,out_specs=spec,
                                 check_vma=False)(reshard(x.astype(jnp.bfloat16),spec)).astype(jnp.float32)
        if x.ndim==3:
            return gm._newtonschulz_padded_stack_sharded(x,5,1.e-8,"quintic",target_sharding=gm._target_named_sharding(p))
        return gm._zeropower_via_newtonschulz_replicated(x,5,1.e-8,"quintic")

    z=jax.tree.map(orth,m,grads,params,is_leaf=is_none)
    def update_var(v,d):
        return None if v is None else .95*v + .05*jnp.mean(jnp.square(d),axis=axis(d),keepdims=True)
    v=jax.tree.map(update_var,state.moment,z,is_leaf=is_none)
    direction=jax.tree.map(lambda d,h: None if d is None else d*jax.lax.rsqrt(h+1.e-12),z,v,is_leaf=is_none)
    return direction,PolarState(m,v)


def update_on_sphere(params,directions,lr):
    def one(p,d):
        if p is None:return None
        if p.ndim==4 and jax.default_backend()=="gpu":
            from .sphere import update
            return update(p,d,lr)
        # In particular, each routed expert has its own norm and resides
        # entirely on one device through momentum and orthogonalization.
        norm=lambda x:jnp.sqrt(jnp.sum(jnp.square(x),axis=(-2,-1),keepdims=True))
        mag=norm(p)
        nxt=_pin_sharding(p-lr*d*mag/jnp.maximum(norm(d),1.e-12),p)
        return nxt*(mag/jnp.maximum(norm(nxt),1.e-12))-p
    return jax.tree.map(one,params,directions,is_leaf=is_none)
