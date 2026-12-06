"""A sparse output head that can boost continuations observed earlier in the row.

Each order nominates the successor of the nearest earlier matching suffix.
The head learns a log-odds adjustment from the residual, match distance and
agreement of the two most recent occurrences. All matches are left-looking.
"""
from . import links
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard

ORDERS = (1, 2, 3, 4, 6, 8)


def fingerprints(tokens):
    b, length = tokens.shape
    padded = jnp.pad(tokens, ((0, 0), (ORDERS[-1]-1, 0)), constant_values=16384)
    h = jnp.zeros((b, length), jnp.uint32)
    grams = []
    for lag in range(ORDERS[-1]):
        offset = ORDERS[-1] - 1 - lag
        older = padded[:, offset:offset+length].astype(jnp.uint32)
        h = h * jnp.uint32(0x9E3779B1) + (older + 1)
        if lag + 1 in ORDERS:
            grams.append(h)
    return jnp.stack(grams, axis=1)


def recurrence_basis(count, gap, age, valid):
    """Four signals about the *observed tokens*, available before predicting a successor."""
    longest = valid.astype(jnp.int32).sum(axis=-1)
    log2 = lambda x: jnp.log2(jnp.maximum(x, 1).astype(jnp.float32))
    # Linearly interpolate eight centers per quantity. The projection is trained end to end.
    features = jnp.stack((log2(1 + count), log2(gap) * (7./12.),
                          log2((age + 1.) / (count + 1.)) * (7./12.), longest), axis=-1)
    center = jnp.arange(8, dtype=jnp.float32)
    return jnp.maximum(0., 1. - jnp.abs(jnp.clip(features, 0., 7.)[..., None] - center)).reshape(*count.shape, 32)


def row_features(tokens):
    """Batch computation via one stable sort for each suffix length and row."""
    b, length = tokens.shape
    gram = fingerprints(tokens)
    positions = jnp.arange(length)
    ranks = jnp.broadcast_to(positions, gram.shape)
    # A stable sort orders equal fingerprints chronologically.
    sorted_g, order = jax.lax.sort_key_val(gram, ranks, dimension=2, is_stable=True)
    indices = (jnp.arange(b)[:, None, None], jnp.arange(len(ORDERS))[None, :, None], order)
    inverse = jnp.zeros_like(order).at[indices].set(ranks)
    eos_ends = jnp.where(tokens == 1, positions + 1, 0)
    seg = jax.lax.associative_scan(jnp.maximum, jnp.pad(eos_ends[:, :-1], ((0, 0),(1, 0))), axis=1)
    earliest = seg[:, None, :] + jnp.array(ORDERS)[None, :, None] - 1

    def previous(n):
        rank = jnp.maximum(0, inverse - n)
        s = jnp.take_along_axis(order, rank, axis=-1)
        match = jnp.take_along_axis(sorted_g, rank, axis=-1) == gram
        valid = (inverse >= n) & match & (s >= earliest)
        candidate = jnp.take_along_axis(tokens[:, None, :], jnp.minimum(s + 1, length - 1), axis=-1)
        return s, valid, candidate

    s, valid, candidate = previous(1)
    s2, repeated, second = previous(2)
    distance = jnp.log1p(jnp.maximum(0, positions - s).astype(jnp.float32)) / 6.
    agrees = repeated & (candidate == second)
    trans = lambda a: a.transpose(0, 2, 1)
    idx = links.addresses(trans(s), trans(s2), trans(valid), trans(repeated))
    # In the unigram sort, occurrence rank minus the start of its (id, document) run is
    # precisely the number of previous occurrences of this id in the current document.
    sorted_id = sorted_g[:, 0]
    sorted_seg = jnp.take_along_axis(seg, order[:, 0], axis=-1)
    boundary = (sorted_id[:, 1:] != sorted_id[:, :-1]) | (sorted_seg[:, 1:] != sorted_seg[:, :-1])
    boundary = jnp.pad(boundary, ((0, 0), (1, 0)), constant_values=True)
    first = jax.lax.associative_scan(jnp.maximum, jnp.where(boundary, positions, 0), axis=1)
    count = jnp.take_along_axis(positions - first, inverse[:, 0], axis=1)
    age = positions - seg
    gap = jnp.where(valid[:, 0], positions - s[:, 0], age + 1)
    basis = recurrence_basis(count, gap, age, trans(valid))
    return (*map(trans, (candidate, valid, distance, agrees)), basis, idx)


def step_features(history, pos):
    # Derive fingerprints from the token cache. They are transient in both
    # implementations. The only additional persistent tensor is history.
    gram = fingerprints(history)
    positions = jnp.arange(history.shape[1])
    doc_start = jnp.max(jnp.where((history == 1) & (positions < pos), positions + 1, 0), axis=1)
    earliest = doc_start[:, None, None] + jnp.array(ORDERS)[None, :, None] - 1
    matches = (gram == gram[:, :, pos, None]) & (positions < pos) & (positions >= earliest)
    s = jnp.max(jnp.where(matches, positions, -1), axis=-1)
    second = jnp.max(jnp.where(matches & (positions < s[..., None]), positions, -1), axis=-1)
    candidate = jnp.take_along_axis(history, s + 1, axis=1).astype(jnp.int32)
    candidate2 = jnp.take_along_axis(history, second + 1, axis=1)
    age = pos - doc_start
    count = matches[:, 0].sum(axis=-1)
    basis = recurrence_basis(count, jnp.where(s[:, 0] >= 0, pos - s[:, 0], age + 1), age, s >= 0)
    return (candidate, s >= 0, jnp.log1p((pos - s).astype(jnp.float32)) / 6.,
            (second >= 0) & (candidate == candidate2), basis, links.addresses(s, second, s >= 0, second >= 0))


class CopyHead(eqx.Module):
    weight: jax.Array
    bias: jax.Array
    distance: jax.Array
    agreement: jax.Array

    @classmethod
    def create(cls, dim):
        return cls(jnp.zeros((dim, len(ORDERS))), jnp.array([0.6, 1.1, 1.4, 1.3, 1.1, 1.0]),
                   jnp.full(len(ORDERS), -0.35), jnp.full(len(ORDERS), 0.6))

    def features_for_training(self, tokens):
        spec = P(("replica_dcn", "data", "expert"))
        fn = jax.shard_map(row_features, mesh=get_abstract_mesh(), in_specs=(spec,), out_specs=(spec,)*6,
                           check_vma=False)
        return fn(reshard(tokens, spec))

    def __call__(self, hidden, features):
        ids, valid, distance, agree = features[:4]
        h = hidden.astype(jnp.float32)
        norm = jax.lax.rsqrt(jnp.mean(h*h, axis=-1, keepdims=True) + 1e-6)
        w = self.weight.astype(jnp.float32)
        context = jnp.matmul(h * norm, w, precision=jax.lax.Precision.HIGHEST)
        strength = context + self.bias + self.distance * distance + self.agreement * agree
        return jnp.where(valid, ids, 0), jnp.where(valid, 8. * jnp.tanh(strength / 8.), 0.)


def adjust_logits(logits, ids, boost):
    shape = logits.shape
    raw = logits.reshape(-1, shape[-1])
    idx = ids.reshape(-1, len(ORDERS))
    value = boost.reshape(-1, len(ORDERS)).astype(raw.dtype)
    # Sum coincident nominations in a fixed order, before the single scatter.
    # Only the first nomination writes a nonzero increment to each vocabulary ID.
    same = idx[:, :, None] == idx[:, None, :]
    unique = ~jnp.any(same & jnp.tril(jnp.ones((len(ORDERS), len(ORDERS)), dtype=bool), k=-1), axis=-1)
    delta = jnp.where(unique, (same * value[:, None, :]).sum(axis=-1), 0.).astype(raw.dtype)
    return raw.at[jnp.arange(raw.shape[0])[:, None], idx].add(delta).reshape(shape)
