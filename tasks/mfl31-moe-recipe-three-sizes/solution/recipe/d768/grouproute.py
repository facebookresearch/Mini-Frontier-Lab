"""One expert per group: ownership is fixed, while selection within each group is learned."""
import jax
import jax.numpy as jnp


def choose(logits, k, groups=8, *, bias=None, mode=0):
    size=logits.shape[-1]//groups
    grouped=logits.reshape(*logits.shape[:-1],groups,size)
    # The second best value is the quantile-balancing threshold in the
    # competition for the single slot in each group.
    scores,pair=jax.lax.top_k(grouped,2)
    first=pair[...,0]+size*jnp.arange(groups,dtype=jnp.int32)
    if k==groups:
        return first,scores[...,1:2]
    if mode == 4:
        if k != 2*groups: raise ValueError("paired groups require two experts per group")
        second = pair[...,1]+size*jnp.arange(groups,dtype=jnp.int32)
        return jnp.concatenate((first,second),axis=-1),scores[...,1:2]
    # At inference fill the remaining slots with the best unselected
    # experts across all groups. No expert can be selected twice.
    # Training compares only experts in the same group. Adding a constant to
    # all its balancing biases leaves that choice unchanged. Remove this
    # arbitrary origin before comparing supplemental experts across groups.
    if mode >= 2:
        # A runner-up competes with the actual winner of its group on this token.
        extra_scores = grouped - scores[..., :1]
    elif mode == 1:
        centers = bias.astype(jnp.float32).reshape(groups, size).mean(-1, keepdims=True)
        extra_scores = grouped - centers
    else:
        extra_scores = grouped
    remaining=jnp.where(jnp.arange(size)==pair[...,0:1],-jnp.inf,extra_scores).reshape(logits.shape)
    _,additional=jax.lax.top_k(remaining,k-groups)
    return jnp.concatenate((first,additional),-1),scores[...,1:2]


def dispatch(x, ids, weights, w13, w2, *, experts, private=0):
    """Each rank owns one contiguous group and processes one vote per token.

    Only the narrow latent activations cross ranks. Each rank returns its
    weighted contribution to the owning token shard. There is no capacity
    buffer and no route can be dropped, including with a skewed router.
    """
    from .quack_sm90 import run_local_moe
    local_experts=experts//8
    if private:
        common = x.shape[-1] - 8*private
        # One packet per token per owner: private coordinates, a local
        # expert ID and the vote weight. A BF16 represents IDs 0..95 exactly.
        own = x[:,common:].reshape(-1,8,private)
        header = jnp.pad(jnp.stack(((ids%local_experts).astype(x.dtype),weights.astype(x.dtype)),axis=-1),
                         ((0,0),(0,0),(0,6)))
        packet = jnp.concatenate((own,header),axis=-1)
        recv = jax.lax.all_to_all(packet,'data',split_axis=1,concat_axis=0,tiled=True)[:,0]
        local_x=recv[:,:private]
        if common:
            local_x = jnp.concatenate((jax.lax.all_gather(x[:,:common],'data',axis=0,tiled=True),local_x),-1)
        y=run_local_moe(local_x,recv[:,private:private+1].astype(jnp.int32),recv[:,private+1:private+2],
                        w13,w2,num_experts=local_experts,compressed=True)
        own_y=jax.lax.all_to_all(y[:,common:],'data',split_axis=0,concat_axis=1,tiled=True)
        own_y=(own_y*(8.**.5)).astype(x.dtype)
        if not common:return own_y
        y=jax.lax.psum_scatter(y[:,:common],'data',scatter_dimension=0,tiled=True)
        return jnp.concatenate((y,own_y),axis=-1)
    x = jax.lax.all_gather(x,'data',axis=0,tiled=True)
    sel=jax.lax.all_to_all(ids,'data',split_axis=1,concat_axis=0,tiled=True)%local_experts
    weight=jax.lax.all_to_all(weights,'data',split_axis=1,concat_axis=0,tiled=True)
    contrib=run_local_moe(x,sel,weight,w13,w2,num_experts=local_experts,compressed=True)
    return jax.lax.psum_scatter(contrib,'data',scatter_dimension=0,tiled=True).astype(x.dtype)


def gather_private(x, ids, experts, private):
    """Per-vote input in the same coordinate order seen on each training rank."""
    common = x.shape[-1] - 8 * private
    g = ids // (experts // 8)
    own = x[:, common:].reshape(-1, 8, private)[jnp.arange(ids.shape[0])[:, None], g]
    return jnp.concatenate((jnp.broadcast_to(x[:, None, :common], (*ids.shape, common)), own), axis=-1) if common else own


def combine_private(weighted, ids, experts, private):
    common = weighted.shape[-1] - private
    shared_y = weighted[:, :, :common].sum(axis=1)
    g = ids // (experts // 8)
    own = [jnp.where((g == i)[..., None], weighted[:, :, common:], 0.).sum(axis=1) for i in range(8)]
    return jnp.concatenate([shared_y, jnp.concatenate(own, axis=-1) * (8. ** .5)], axis=-1)


def unpartitioned(x, ids, weights, w13, w2, experts, private):
    from .quack_sm90 import run_local_moe
    per_vote = gather_private(x, ids, experts, private)
    local = run_local_moe(per_vote.reshape(-1, per_vote.shape[-1]), ids.reshape(-1, 1),
                          weights.reshape(-1, 1), w13, w2, num_experts=experts, compressed=True)
    return combine_private(local.reshape(*ids.shape, -1), ids, experts, private)


def marginal_weights(logits, biased, ids, experts, extra, sharpness=1.):
    """Distribute the original group vote over its selected alternatives."""
    groups = 8
    group = ids // (experts // groups)
    base = jax.nn.sigmoid(logits[:, :groups])
    base *= 2.5 / base.sum(axis=-1, keepdims=True)
    s = jnp.take_along_axis(biased, ids, axis=-1)
    best = jnp.take_along_axis(s[:, :groups], group, axis=-1)
    conditional = jnp.exp(sharpness*jnp.minimum(s - best, 0.)) * jnp.where(jnp.arange(ids.shape[-1])<groups, 1., extra)
    sums = (conditional[..., None] * (group[..., None] == jnp.arange(groups))).sum(axis=1)
    return (jnp.take_along_axis(base, group, axis=-1) * conditional
            / jnp.take_along_axis(sums, group, axis=-1))
