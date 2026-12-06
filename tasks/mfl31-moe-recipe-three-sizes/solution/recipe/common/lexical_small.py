"""Eight independent embedding banks for adjacent and skipped token combinations."""
import jax.numpy as jnp

VOCAB = 16384
BANKS = 8


def _mix(key):
    # A reversible 32-bit integer mixer before truncating to a bucket index.
    key = (key ^ (key >> 16)) * jnp.uint32(0x7FEB352D)
    key = (key ^ (key >> 15)) * jnp.uint32(0x846CA68B)
    return key ^ (key >> 16)


def indices(tokens, previous, older, third, buckets):
    """Eight disjoint banks; six adjacent addresses and two with a gap."""
    start = (tokens == 0) | (previous == 1)
    cut2 = start | (previous == 0) | (older == 1)
    cut3 = cut2 | (older == 0) | (third == 1)
    a = tokens.astype(jnp.uint32)
    b = jnp.where(start, VOCAB, previous).astype(jnp.uint32)
    c = jnp.where(cut2, VOCAB, older).astype(jnp.uint32)
    d = jnp.where(cut3, VOCAB, third).astype(jnp.uint32)
    pair = a + (b << 15)
    triple = pair ^ ((c+1) * jnp.uint32(0x9E3779B1))
    quad = triple ^ ((d+1) * jnp.uint32(0x85EBCA77))
    gap2 = a + (c << 15)
    gap3 = a + (d << 15)
    keys = jnp.stack([pair, pair ^ jnp.uint32(0x85EBCA6B),
                      triple, triple ^ jnp.uint32(0xC2B2AE35),
                      quad, quad ^ jnp.uint32(0x165667B1), gap2, gap3], -1)
    return (_mix(keys) & (buckets-1)).astype(jnp.int32) + buckets*jnp.arange(BANKS,dtype=jnp.int32)


def row_indices(tokens, buckets):
    padded = jnp.pad(tokens, ((0,0),(3,0)), constant_values=VOCAB)
    return indices(tokens,padded[:,2:-1],padded[:,1:-2],padded[:,:-3],buckets)
