"""Training-only, document-consistent vocabulary noise."""
import jax
import jax.numpy as jnp

TYPE_DROP_SLOTS = ("spare", "known")
TYPE_DROP_RATE = 0.5
SPARE_FREQUENCY = 1e-8


def _drop_token_types(tokens, counts, key, eos_id, bos_id):
    """Take away what the model has learned about a few token types, one document at a time.

    A position is drawn in a row, and the token type found there loses its own parameters for the whole
    of that document. In a "spare" attempt each of its occurrences is embedded, and predicted, under a
    spare ID that the stream has (almost) never contained, so a spare ID stands for "a symbol this model
    knows nothing about". In a "known" attempt the type trades places with another type, drawn half the
    time from the same row and half the time from the whole vocabulary, so both are used in a way that
    their parameters do not describe. Either way the only guide to the renamed symbols is their earlier
    use in the same document. Each renaming is one-to-one within the document, so no token is added,
    removed or moved.
    """
    rows, length = tokens.shape
    n = len(TYPE_DROP_SLOTS)
    if n == 0:
        return tokens
    k_pos, k_use, k_off, k_row, k_any, k_mix = jax.random.split(key, 6)
    # Spare IDs: those the stream has contained at most once per hundred million tokens so far.
    spare = (counts <= SPARE_FREQUENCY * jnp.sum(counts)).at[jnp.array([bos_id, eos_id])].set(False)
    n_spare = jnp.sum(spare.astype(jnp.int32))
    spare_ids = jnp.argsort(jnp.logical_not(spare), stable=True)
    pos = jax.random.randint(k_pos, (rows, n), 0, length)
    use = jax.random.uniform(k_use, (rows, n)) < TYPE_DROP_RATE
    is_eos = (tokens == eos_id).astype(jnp.int32)
    doc = jnp.cumsum(is_eos, axis=-1) - is_eos
    kind = jnp.take_along_axis(tokens, pos, axis=1)
    home = jnp.take_along_axis(doc, pos, axis=1)
    offset = jax.random.randint(k_off, (rows, 1), 0, jnp.maximum(n_spare, 1))
    unknown = spare_ids[(offset + jnp.arange(n)) % jnp.maximum(n_spare, 1)]
    nearby = jnp.take_along_axis(tokens, jax.random.randint(k_row, (rows, n), 0, length), axis=1)
    anywhere = jax.random.randint(k_any, (rows, n), 0, counts.shape[0])
    known = jnp.where(jax.random.uniform(k_mix, (rows, n)) < 0.5, nearby, anywhere)
    to_spare = jnp.array([slot == "spare" for slot in TYPE_DROP_SLOTS])
    other = jnp.where(to_spare, unknown, known)

    def special(t):
        return (t == eos_id) | (t == bos_id)

    use = use & ~special(kind) & ~special(other) & (other != kind) & ~spare[kind]
    use = use & (~to_spare | (n_spare >= n))
    out = tokens
    for k in range(n):
        ok = use[:, k]
        for j in range(k):
            # Two attempts in one document must not share a type, or the renaming would merge types.
            shared = ((kind[:, k] == kind[:, j]) | (kind[:, k] == other[:, j])
                      | (other[:, k] == kind[:, j]) | (other[:, k] == other[:, j]))
            ok = ok & ~(use[:, j] & (home[:, j] == home[:, k]) & shared)
        use = use.at[:, k].set(ok)
        here = ok[:, None] & (doc == home[:, k, None])
        out = jnp.where(here & (tokens == kind[:, k, None]), other[:, k, None],
                        jnp.where(here & (tokens == other[:, k, None]), kind[:, k, None], out))
    return _mark_style(out, jax.random.fold_in(key, 2161), eos_id, bos_id)


def _byte(c):
    """Primitive ID for printable ASCII or ASCII whitespace in this byte BPE."""
    code = ord(c)
    return 8 + code - 33 if code >= 33 else 196 + code


def _mix(x):
    x = x.astype(jnp.uint32)
    x = (x ^ (x >> 16)) * jnp.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * jnp.uint32(0x846ca68b)
    return x ^ (x >> 16)


def _mark_style(tokens, key, eos_id, bos_id):
    """Change the typography of some training documents by composing type swaps.

    The first exchanges two paired marks as a unit. The second nominates a
    type by an observed repeat and trades it with a whitespace symbol. Neither
    operation moves or inserts a token. All choices are per document or row
    and the same mapping is applied to the input and all its training targets.
    """
    rows, length = tokens.shape
    kdoc, kprobe, kdraw, kuse = jax.random.split(key, 4)
    is_eos = (tokens == eos_id).astype(jnp.int32)
    doc = jnp.cumsum(is_eos, axis=1) - is_eos
    salt = jax.random.bits(kdoc, (rows, 1))
    choice = _mix(salt + doc.astype(jnp.uint32))
    # The byte alphabet is algorithmic. No merge vocabulary or text is used.
    left = jnp.asarray([_byte(c) for c in '([<{'])
    right = jnp.asarray([_byte(c) for c in ')]>}'])
    a = ((choice >> 8) & 3).astype(jnp.int32)
    b = (a + 1 + ((choice >> 16) % 3).astype(jnp.int32)) % 4
    active = (choice & 255) < 112
    paired = jnp.where(tokens == left[a], left[b], jnp.where(tokens == right[a], right[b],
             jnp.where(tokens == left[b], left[a], jnp.where(tokens == right[b], right[a], tokens))))
    out = jnp.where(active, paired, tokens)
    # Sample a repeated type uniformly over its positions in the row, using
    # an independent random priority. Ignore row starts and special tokens.
    prev = jnp.pad(out[:, :-1], ((0,0),(1,0)), constant_values=-1)
    valid = (out == prev) & (out >= 8)
    priority = jax.random.bits(kprobe, (rows, length))
    pos = jnp.argmax(jnp.where(valid, priority, jnp.uint32(0)), axis=1)[:,None]
    source = jnp.take_along_axis(out, pos, axis=1)
    home = jnp.take_along_axis(doc, pos, axis=1)
    ok = jnp.take_along_axis(valid, pos, axis=1) & (jax.random.uniform(kuse,(rows,1)) < .55)
    whitespace = jnp.array([_byte(c) for c in ' \n\t\n '])
    dest = whitespace[jax.random.randint(kdraw, (rows,1), 0, len(whitespace))]
    here = (doc == home) & ok
    return jnp.where(here & (out == source), dest, jnp.where(here & (out == dest), source, out))
