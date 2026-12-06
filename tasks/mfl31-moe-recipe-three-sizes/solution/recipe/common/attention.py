"""Causal prefill and ring-buffer attention with the same chronological reduction."""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


@triton.jit
def _attention(q, k, v, position, out, Q: tl.constexpr, S: tl.constexpr, H: tl.constexpr, KV: tl.constexpr,
               D: tl.constexpr, WINDOW: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    kv_head = head // (H // KV)
    row = block * M + tl.arange(0, M)
    dim = tl.arange(0, D)
    base = tl.load(position)
    qi = base + row
    q_ptr = ((batch * Q + row[:, None]) * H + head) * D + dim[None, :]
    query = tl.load(q + q_ptr, mask=row[:, None] < Q, other=0.).to(tl.float32)
    q_high = query.to(tl.float16)
    q_low = (query - q_high.to(tl.float32)).to(tl.float16)
    maximum = tl.full((M,), -1e30, tl.float32)
    normalizer = tl.full((M,), 0, tl.float32)
    accum = tl.full((M, D), 0, tl.float32)
    first_tile = tl.maximum(0, base + block * M - WINDOW + 1) // N
    end_tile = (base + tl.minimum((block + 1) * M, Q) - 1) // N + 1
    for tile in range(first_tile, end_tile):
        key_pos = tile * N + tl.arange(0, N)
        slot = key_pos % S
        kv_ptr = ((batch * S + slot[:, None]) * KV + kv_head) * D + dim[None, :]
        key = tl.load(k + kv_ptr).to(tl.float16)
        val = tl.load(v + kv_ptr).to(tl.float16)
        scores = (tl.dot(q_high, tl.trans(key)) + tl.dot(q_low, tl.trans(key))) * (D ** -0.5)
        allowed = (key_pos[None, :] <= qi[:, None]) & (key_pos[None, :] > qi[:, None] - WINDOW)
        masked = tl.where(allowed, scores, -1e30)
        next_max = tl.maximum(maximum, tl.max(masked, 1))
        alpha = tl.exp(maximum - next_max)
        prob = tl.where(allowed, tl.exp(masked - next_max[:, None]), 0.)
        normalizer = normalizer * alpha + tl.sum(prob, 1)
        prob_high = prob.to(tl.float16)
        prob_low = (prob - prob_high.to(tl.float32)).to(tl.float16)
        accum = accum * alpha[:, None] + (tl.dot(prob_high, val) + tl.dot(prob_low, val))
        maximum = next_max
    tl.store(out + q_ptr, accum / tl.maximum(normalizer[:, None], 1e-20), mask=row[:, None] < Q)


def causal_attention(query, keys, values, first_position, window):
    batch, queries, heads, size = query.shape
    slots, kv_heads = keys.shape[1:3]
    m, n = 32, 64
    return jt.triton_call(query, keys, values, first_position, kernel=_attention,
                          out_shape=jax.ShapeDtypeStruct(query.shape, jnp.float32),
                          grid=(triton.cdiv(queries, m), heads, batch), Q=queries, S=slots, H=heads, KV=kv_heads,
                          D=size, WINDOW=window, M=m, N=n, num_warps=4, num_stages=2, name="causal_attention")
