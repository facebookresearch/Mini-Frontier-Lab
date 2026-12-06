"""Dropless grouped 16-bit matrix multiplication with an FP32 result.

A tile owns at most 64 consecutive assignments to one expert. The grid size
is bounded by the total row tiles plus a single partial tile per expert.
"""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


@triton.jit
def _kernel(x, w, group_for_tile, starts, tile_starts, y,
            K: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    group = tl.load(group_for_tile + tile)
    if group < E:
        lo = tl.load(starts + group)
        hi = tl.load(starts + group + 1)
        first_tile = tl.load(tile_starts + group)
        rows = lo + (tile - first_tile) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for block in range(tl.cdiv(K, BK)):
            inner = block * BK + kk
            a = tl.load(x + rows[:, None] * K + inner[None, :],
                        (rows[:, None] < hi) & (inner[None, :] < K), 0.)
            b = tl.load(w + group * K * N + inner[:, None] * N + cols[None, :],
                        (inner[:, None] < K) & (cols[None, :] < N), 0.)
            acc = tl.dot(a, b, acc)
        tl.store(y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < hi) & (cols[None, :] < N))


def grouped_matmul(x, w, counts):
    if jax.default_backend() != "gpu":
        from .hostdot import grouped
        return grouped(x, w, counts)
    m, k = x.shape
    e, _, n = w.shape
    bm, bn, bk = 64, 64, 32
    starts = jnp.cumulative_sum(counts, include_initial=True)
    tile_starts = jnp.cumulative_sum((counts + bm - 1) // bm, include_initial=True)
    # For a decode call there can be fewer assignments than experts.
    # Each nonempty tile owns at least one assignment.
    tiles = min(m, triton.cdiv(m, bm) + e)
    groups = jnp.searchsorted(tile_starts[1:], jnp.arange(tiles), side="right", method="scan_unrolled")
    return jt.triton_call(
        x, w, groups, starts, tile_starts, kernel=_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid=(tiles, triton.cdiv(n, bn)), K=k, N=n, E=e, BM=bm, BN=bn, BK=bk,
        num_stages=3, num_warps=4, name="expert_prefill_gemm",
    )


@triton.jit
def _active(x, w, choices, out, K: tl.constexpr, N: tl.constexpr, REPEAT: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    assignment = tl.program_id(0)
    group = tl.load(choices + assignment)
    row = tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        inner = block * BK + tl.arange(0, BK)
        a = tl.load(x + (assignment // REPEAT + row[:, None]) * K + inner[None, :],
                    (row[:, None] == 0) & (inner[None, :] < K), 0.)
        b = tl.load(w + (group * K + inner[:, None]) * N + col[None, :],
                    (inner[:, None] < K) & (col[None, :] < N), 0.)
        acc = tl.dot(a, b, acc)
    tl.store(out + (assignment + row[:, None]) * N + col[None, :], acc,
             (row[:, None] == 0) & (col[None, :] < N))


def active_matmul(x, w, choices, repeat):
    """One expert product per active assignment in a small decode batch."""
    _, k, n = w.shape
    count = choices.size
    bm, bn, bk = 64, 64, 32
    return jt.triton_call(x, w, choices, kernel=_active, out_shape=jax.ShapeDtypeStruct((count, n), jnp.float32),
                          grid=(count, triton.cdiv(n, bn)), K=k, N=n, REPEAT=repeat, BM=bm, BN=bn, BK=bk,
                          num_stages=3, num_warps=4, name="expert_decode_gemm")
