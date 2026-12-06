"""Single-pass Gram statistics for matrix-wise MuonH.

If a = -eta ||p||/||d||, then ||p+a d||²/||p||² is
1+(2a<p,d>+a²||d||²)/||p||². Only three reductions of the original arrays
are needed, with no temporary updated matrix and no second normalization pass.
"""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from jax.sharding import PartitionSpec as P,get_abstract_mesh,reshard


@triton.jit
def _sum(PARAM,DIR,OUT,D:tl.constexpr,BLOCKS:tl.constexpr,BS:tl.constexpr):
    i=tl.program_id(0);m=tl.program_id(1)
    j=i*BS+tl.arange(0,BS)
    p=tl.load(PARAM+m*D+j,j<D,0.).to(tl.float32)
    d=tl.load(DIR+m*D+j,j<D,0.).to(tl.float32)
    out=OUT+(m*BLOCKS+i)*3
    tl.store(out,tl.sum(p*p,0));tl.store(out+1,tl.sum(d*d,0));tl.store(out+2,tl.sum(p*d,0))


def factors(stats,eta):
    p2,d2,pd=stats[...,0,None,None],stats[...,1,None,None],stats[...,2,None,None]
    nonzero=(p2>1.e-24)&(d2>1.e-24)
    p2=jnp.maximum(p2,1.e-24)
    a=jnp.where(nonzero,-eta*jnp.sqrt(p2)*jax.lax.rsqrt(jnp.maximum(d2,1.e-24)),0.)
    t=a*(2.*pd+a*d2)/p2
    # expm1 avoids cancellation in (scale-1)*p at the end of a long decay.
    correction=jnp.expm1(-.5*jnp.log1p(jnp.maximum(t,-.999)))
    return correction, a*(1.+correction)


def local(p,d,lr):
    rows=p.shape[-2]*p.shape[-1];bs=1024;b=triton.cdiv(rows,bs)
    stats=jt.triton_call(p,d,kernel=_sum,out_shape=jax.ShapeDtypeStruct((*p.shape[:-2],b,3),jnp.float32),
                         grid=(b,p.size//rows),D=rows,BLOCKS=b,BS=bs,num_warps=4,name="expert_gram_statistics").sum(axis=-2)
    off,step=factors(stats,lr)
    return off*p+step*d


def update(p,d,lr):
    spec=P(None,('data','expert'),None,None)
    return jax.shard_map(local,mesh=get_abstract_mesh(),in_specs=(spec,spec,P()),out_specs=spec,check_vma=False)(
                                  reshard(p,spec),reshard(d,spec),reshard(lr,P()))
