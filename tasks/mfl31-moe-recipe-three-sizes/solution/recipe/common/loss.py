"""Cross-entropy for a vocabulary head mixed with the contextual neural cache."""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard


@triton.jit
def _cross_entropy(logits, labels, weight, ids, boosts, masses, loss, dlogits, dmasses,
                   V: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, V)
    z = tl.load(logits + row * V + cols).to(tl.float32)
    for vote in tl.static_range(K):
        idx = tl.load(ids + row * K + vote)
        change = tl.load(boosts + row * K + vote).to(tl.float32)
        z = z + tl.where(cols == idx, change, 0.)
    y = tl.load(labels + row)
    w = tl.load(weight + row)
    maximum = tl.max(z, 0)
    ez = tl.exp(z - maximum)
    partition = tl.sum(ez, 0)
    lse = tl.log(partition) + maximum
    lm = tl.sum(tl.where(cols == y, z, 0.), 0) - lse
    total = tl.load(masses + 2 * row)
    matching = tl.load(masses + 2 * row + 1)
    best = tl.maximum(lm, matching)
    log_target = best + tl.log(tl.exp(lm - best) + tl.exp(matching - best))
    log_total = tl.maximum(total, 0.) + tl.log(1. + tl.exp(-tl.abs(total)))
    lm_frac = tl.exp(lm - log_target)
    # A small uniform component in the training target regularizes every vocabulary logit,
    # including those with very few positive examples. No probability adjustment at evaluation.
    smooth = 0.002
    ce = (1. - smooth) * (log_total - log_target) + smooth * (lse - tl.sum(z, 0) / V)
    tl.store(loss + row, (ce + 0.0001 * lse * lse) * w)
    supervised = (1. - smooth) * lm_frac
    grad = (ez * ((supervised + smooth + 0.0002 * lse) / partition)
            - (cols == y).to(tl.float32) * supervised - smooth / V) * w
    tl.store(dlogits + row * V + cols, grad)
    tl.store(dmasses + 2 * row, tl.sigmoid(total) * ((1. - smooth) * w))
    tl.store(dmasses + 2 * row + 1, -tl.exp(matching - log_target) * ((1. - smooth) * w))


def _tile(h, head, y, mask, ids, boost, mass):
    z=jnp.matmul(h,head)
    specs=(jax.ShapeDtypeStruct(y.shape,jnp.float32),
           jax.ShapeDtypeStruct(z.shape,z.dtype),jax.ShapeDtypeStruct(mass.shape,jnp.float32))
    return jt.triton_call(z,y,mask,ids,boost,mass,kernel=_cross_entropy,out_shape=specs,
                          grid=(y.shape[0],),V=head.shape[-1],K=ids.shape[-1],
                          num_warps=8,name="mixture_cross_entropy")


def _forward(h, head, labels, mask, ids, boost, masses):
    # Cross entropy is scalar downstream. Consume its vocabulary gradient
    # while the token tile is live, saving just the small upstream gradients.
    size=min(8192,h.shape[0])
    def tile(x):
        return x.reshape(-1,size,*x.shape[1:])
    def one(carry,piece):
        x,y,m,i,b,ms=piece
        loss,dz,dm=_tile(x,head,y,m,i,b,ms)
        dx=jnp.matmul(dz,head.T,preferred_element_type=jnp.float32)
        dw=jnp.matmul(x.T,dz,preferred_element_type=jnp.float32)
        db=jnp.take_along_axis(dz,i,axis=-1)
        return (carry[0]+loss.sum(),carry[1]+dw),(dx,db,dm)
    zero=(jnp.zeros((),jnp.float32),jnp.zeros(head.shape,jnp.float32))
    (loss,dw),(dx,db,dm)=jax.lax.scan(one,zero,tuple(tile(v) for v in (h,labels,mask,ids,boost,masses)))
    return loss,(dx.reshape(h.shape),dw,db.reshape(boost.shape),dm.reshape(masses.shape),h.dtype)


@jax.custom_vjp
def _loss(h,head,labels,mask,ids,boost,masses):
    return _forward(h,head,labels,mask,ids,boost,masses)[0]


def _fwd(h,head,labels,mask,ids,boost,masses):
    loss,(dx,dw,db,dm,_)=_forward(h,head,labels,mask,ids,boost,masses)
    return loss,(dx,dw,db,dm)


def _backward(res,g):
    dx,dw,db,dm=res
    return (dx*g).astype(jnp.bfloat16),(dw*g).astype(jnp.bfloat16),None,None,None,db.astype(jnp.float32)*g,dm*g


_loss.defvjp(_fwd,_backward)


def language_loss(h, head, labels, mask, ids, boost, masses):
    axes = ("replica_dcn", "data", "expert")
    rows = P(axes)
    specs = (rows, P(), rows, rows, rows, rows, rows)

    def local(x, weights, y, weight, choices, changes, mass):
        loss = _loss(x.reshape(-1, x.shape[-1]), weights, y.reshape(-1), weight.reshape(-1),
                     choices.reshape(-1, choices.shape[-1]), changes.reshape(-1, changes.shape[-1]), mass.reshape(-1, 2))
        return jax.lax.psum(loss, axes) / jax.lax.psum(weight.sum(), axes)

    values = (h, head, labels, mask, ids, boost, masses)
    return jax.shard_map(local, mesh=get_abstract_mesh(), in_specs=specs, out_specs=P(), check_vma=False)(
        *(reshard(a, s) for a, s in zip(values, specs, strict=True)))
