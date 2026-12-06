"""One winning expert and the balancing threshold for each group during training."""
from functools import partial

import jax
import jax.numpy as jnp
import jax_triton as jt
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard
import triton
import triton.language as tl


@triton.jit
def _select(X, BIAS, ID, SECOND, T:tl.constexpr, GROUPS:tl.constexpr, E:tl.constexpr,
            R:tl.constexpr, C:tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    group = row % GROUPS
    bias = tl.load(BIAS + group[:,None] * E + col[None,:], col[None,:] < E, 0.).to(tl.float32)
    legal = (row[:,None] < T * GROUPS) & (col[None,:] < E)
    raw = tl.load(X + row[:,None] * E + col[None,:], legal, -float("inf"))
    val = tl.where(legal,raw.to(tl.float32) + bias,-float("inf"))
    best = tl.max(val,axis=1)
    first = tl.min(tl.where(val == best[:,None],col[None,:],C),axis=1)
    second = tl.max(tl.where(col[None,:] == first[:,None],-float("inf"),val),axis=1)
    tl.store(ID+row,group*E+first,row < T*GROUPS)
    tl.store(SECOND+row,second,row < T*GROUPS)


def local(x,bias,groups=8,rows=16):
    t,n=x.shape; e=n//groups
    return jt.triton_call(x,bias,kernel=_select,
        out_shape=(jax.ShapeDtypeStruct((t,groups),jnp.int32),
                   jax.ShapeDtypeStruct((t,groups,1),jnp.float32)),
        grid=(triton.cdiv(t*groups,rows),),T=t,GROUPS=groups,E=e,R=rows,C=triton.next_power_of_2(e),
        num_warps=4,name="group_winners")


def training(x,bias):
    # Indices are discrete, and the quantile controller does not backpropagate.
    # The differentiable gate still gathers the unbiased logits outside the kernel.
    tok=P(("replica_dcn","data","expert"),None)
    return jax.shard_map(local,mesh=get_abstract_mesh(),in_specs=(tok,P()),
                         out_specs=(tok,P(("replica_dcn","data","expert"),None,None)),check_vma=False)(
        reshard(jax.lax.stop_gradient(x),tok),reshard(jax.lax.stop_gradient(bias),P()))
