"""Causal, multihash embeddings for adjacent pairs and triples of token IDs."""
import jax.numpy as jnp

VOCAB = 16384
BANKS = 4


def _mix(key):
    # A reversible 32-bit integer mixer before truncating to a bucket index.
    key = (key ^ (key >> 16)) * jnp.uint32(0x7FEB352D)
    key = (key ^ (key >> 15)) * jnp.uint32(0x846CA68B)
    return key ^ (key >> 16)


def indices(tokens, previous, older, buckets):
    """Compute two independent addresses per order with disjoint tables."""
    start = (tokens == 0) | (previous == 1)
    older = jnp.where(start | (previous == 0) | (older == 1), VOCAB, older)
    previous = jnp.where(start, VOCAB, previous)
    pair = tokens.astype(jnp.uint32) + (previous.astype(jnp.uint32) << 15)
    triple = pair ^ ((older.astype(jnp.uint32) + 1) * jnp.uint32(0x9E3779B1))
    keys = jnp.stack([pair, pair ^ jnp.uint32(0x85EBCA6B), triple, triple ^ jnp.uint32(0xC2B2AE35)], -1)
    return (_mix(keys) & (buckets - 1)).astype(jnp.int32) + buckets * jnp.arange(BANKS, dtype=jnp.int32)


def row_indices(tokens, buckets):
    padded = jnp.pad(tokens, ((0, 0), (2, 0)), constant_values=VOCAB)
    return indices(tokens, padded[:, 1:-1], padded[:, :-2], buckets)
