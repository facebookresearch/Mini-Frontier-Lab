"""Identical per-position reductions in parallel and incremental inference."""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


@triton.jit
def _conv(x, taps, history, out, N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, TAPS: tl.constexpr,
          DECODE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    time = (index // D) % S
    ch = index % D
    acc = tl.load(x + index, valid, 0.).to(tl.float16).to(tl.float32) * tl.load(taps + ch).to(tl.float32)
    for lag in tl.static_range(1, TAPS):
        if DECODE:
            address = ((index // D) * (TAPS - 1) + lag - 1) * D + ch
            previous = tl.load(history + address, valid, 0.).to(tl.float32)
        else:
            previous = tl.load(x + index - lag * D, valid & (time >= lag), 0.).to(tl.float16).to(tl.float32)
        weight = tl.load(taps + lag * D + ch).to(tl.float32)
        acc = tl.fma(previous, weight, acc)
    tl.store(out + index, acc, valid)


def convolve(x, taps, history=None):
    step = history is not None
    length = 1 if step else x.shape[1]
    return jt.triton_call(x, taps, history if step else x, kernel=_conv,
                          out_shape=jax.ShapeDtypeStruct(x.shape, jnp.float32),
                          grid=(triton.cdiv(x.size, 256),), N=x.size, S=length, D=x.shape[-1], TAPS=taps.shape[0],
                          DECODE=step, BLOCK=256, num_warps=4, name="causal_convolution")


@triton.jit
def _rotary(x, position, frequency, out, S: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    feat = tl.arange(0, D)
    index = row * D + feat
    current = tl.load(x + index).to(tl.float32)
    other = tl.load(x + row * D + (feat ^ (D // 4))).to(tl.float32)
    phase = tl.load(position + (row // H) % S).to(tl.float32) * tl.load(frequency + feat % (D // 4))
    co = tl.cos(phase)
    si = tl.sin(phase)
    rotated = tl.fma(tl.where(feat < D // 4, -si, si), other, co * current)
    tl.store(out + index, tl.where(feat < D // 2, rotated, current))


def rotary(x, position, theta):
    heads, d = x.shape[-2:]
    quarter = d // 4
    frequency = theta ** (-jnp.arange(quarter, dtype=jnp.float32) / quarter)
    pos = jnp.atleast_1d(position)
    return jt.triton_call(x, pos, frequency, kernel=_rotary, out_shape=jax.ShapeDtypeStruct(x.shape, jnp.float32),
                          grid=(x.size // d,), S=pos.size, H=heads, D=d, num_warps=2, name="half_rotary")


@triton.jit
def _combine(values, selected, out, K: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, BK:tl.constexpr,EXTRA:tl.constexpr):
    row = tl.program_id(0)
    feat = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    choice = tl.arange(0, BK)
    prob = tl.where(choice<K,tl.sigmoid(tl.load(selected + row * K + choice,choice<K,0.).to(tl.float32)),0.)
    if EXTRA != 1.:
        prob *= tl.where(choice<8,1.,EXTRA)
    prob = prob * (2.5 / tl.sum(prob, 0))
    v = tl.load(values + (row * K + choice[:, None]) * D + feat[None, :], (feat[None, :] < D) & (choice[:, None]<K), 0.)
    tl.store(out + row * D + feat, tl.sum(v * prob[:, None], 0), feat < D)


def routed_sum(values, selected,extra=1.):
    tokens, k, d = values.shape
    return jt.triton_call(values, selected, kernel=_combine, out_shape=jax.ShapeDtypeStruct((tokens, d), jnp.float32),
                          grid=(tokens, triton.cdiv(d, 64)), K=k, D=d, BLOCK=64, BK=triton.next_power_of_2(k),EXTRA=extra,num_warps=4,
                          name="weighted_expert_sum")



@triton.jit
def _combine_private(V, Z, ID, O, K: tl.constexpr, C: tl.constexpr, P: tl.constexpr,
                     E: tl.constexpr, EXTRA: tl.constexpr, BK: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    f = tl.program_id(1) * N + tl.arange(0, N)
    rank = tl.arange(0, BK)
    group = tl.load(ID + row * K + rank, rank < K, 0) // (E // 8)
    raw = tl.load(Z + row * K + rank, rank < K, 0.).to(tl.float32)
    vote = tl.where(rank < K, tl.sigmoid(raw) * tl.where(rank < 8, 1., EXTRA), 0.)
    vote = vote * (2.5 / tl.sum(vote, 0))
    shared = f < C
    lane = tl.where(shared, f, C + (f - C) % P)
    valid = (rank[:, None] < K) & (f[None, :] < C + 8 * P)
    x = tl.load(V + (row * K + rank[:, None]) * (C + P) + lane[None, :], valid, 0.).to(tl.float32)
    take = shared[None, :] | (group[:, None] == ((f - C) // P)[None, :])
    total = tl.sum(tl.where(take, x * vote[:, None], 0.), 0)
    total = total * tl.where(shared, 1., 2.8284271247461903)
    tl.store(O + row * (C + 8 * P) + f, total, f < C + 8 * P)


def private_routed_sum(values, selected, ids, experts, private, extra):
    """Identical FP32 vote and feature sums, whether computing one position or all of them."""
    rows, k, d = values.shape
    common = d - private
    width = common + 8 * private
    return jt.triton_call(values, selected, ids, kernel=_combine_private,
                          out_shape=jax.ShapeDtypeStruct((rows, width), jnp.float32),
                          grid=(rows, triton.cdiv(width, 64)), K=k, C=common, P=private, E=experts,
                          EXTRA=extra, BK=triton.next_power_of_2(k), N=64,
                          num_warps=4, name="group_private_vote_sum")
