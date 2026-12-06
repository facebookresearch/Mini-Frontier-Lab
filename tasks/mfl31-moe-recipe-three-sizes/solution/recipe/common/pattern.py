"""A long-context bias for the model's own pointer attention, using only its token history."""
import jax.numpy as jnp


def reweight(affinity, tokens, qpos, starts, gain, keep):
    # Compare the 16 observed tokens ending at query t to the 16 tokens
    # preceding each possible pointer value j. A position can get the
    # bonus only if that entire history is in the query's document.
    length = tokens.shape[1]
    padded = jnp.pad(tokens.astype(jnp.uint32), ((0, 0), (16, 0)), constant_values=16384)
    count = jnp.zeros(affinity.shape, dtype=jnp.uint8)
    for pair in range(8):
        i = 15 - 2*pair
        packed = padded[:,i:i+length+1] | (padded[:,i-1:i+length] << 16)
        delta = packed[:,qpos+1,None] ^ packed[:,None,:length]
        count = count + ((delta & 65535) == 0).astype(jnp.uint8) + ((delta >> 16) == 0).astype(jnp.uint8)
        if pair == 3:
            eight = count
    span = jnp.arange(length) - starts[...,None]
    short = jnp.where(eight >= 7, 1.1, jnp.where(eight >= 6, .35, 0.))
    long = jnp.where(count >= 14, 1.6, jnp.where(count >= 12, .6, 0.))
    bonus = jnp.where(span >= 8, short, 0.) + jnp.where(span >= 16, long, 0.)
    weighted = affinity * jnp.exp(gain * bonus)
    # Preserve some or all of the pointer's learned total odds against
    # the vocabulary head. This is a normalization of current attention.
    ratio = jnp.sum(affinity,-1,keepdims=True) / jnp.maximum(jnp.sum(weighted,-1,keepdims=True), 1.e-30)
    return weighted * (ratio if keep == 1. else jnp.sqrt(ratio))
