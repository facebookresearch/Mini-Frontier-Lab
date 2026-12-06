"""One accumulation order for a dense projection at any number of query positions."""
import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl


@triton.jit
def _linear(x, w, y, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    high = tl.full((BM, BN), 0, tl.float32)
    low = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        kk = tile * BK + tl.arange(0, BK)
        a = tl.load(x + rows[:, None] * K + kk[None, :], (rows[:, None] < M) & (kk[None, :] < K), 0.).to(tl.float32)
        b = tl.load(w + kk[:, None] * N + cols[None, :], (kk[:, None] < K) & (cols[None, :] < N), 0.).to(tl.float16)
        a_high = a.to(tl.float16)
        a_low = (a - a_high.to(tl.float32)).to(tl.float16)
        high = tl.dot(a_high, b, high)
        low = tl.dot(a_low, b, low)
    tl.store(y + rows[:, None] * N + cols[None, :], high + low, (rows[:, None] < M) & (cols[None, :] < N))


def matrix(x, w):
    if jax.default_backend() != "gpu":
        with jax.enable_x64():
            dt = jnp.float64 if x.dtype == jnp.float64 else jnp.float32
            return jnp.matmul(x.astype(jnp.float64), w.astype(jnp.float64), precision=jax.lax.Precision.HIGHEST).astype(dt)
    k, n = w.shape
    flat = x.reshape(-1, k)
    m = flat.shape[0]
    bm, bn, bk = 32, 64, 32
    out = jt.triton_call(flat, w, kernel=_linear, out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
                         grid=(triton.cdiv(m, bm), triton.cdiv(n, bn)), M=m, K=k, N=n,
                         BM=bm, BN=bn, BK=bk, num_warps=4, num_stages=2, name="inference_linear")
    return out.reshape(*x.shape[:-1], n)


@triton.jit
def _normalize(x, weights, out, D: tl.constexpr, EPS: tl.constexpr, HAS_WEIGHT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    xx = tl.load(x + row * D + d, d < D, 0.).to(tl.float32)
    scale = tl.rsqrt(tl.sum(xx * xx, 0) / D + EPS)
    if HAS_WEIGHT:
        w = tl.load(weights + d, d < D, 0.).to(tl.float32)
    else:
        w = tl.load(weights).to(tl.float32)
    tl.store(out + row * D + d, xx * scale * w, d < D)


def normalized(x, weight, eps):
    if jax.default_backend() != "gpu":
        return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), -1, keepdims=True) + eps) * weight
    w = jnp.asarray(weight)
    width = x.shape[-1]
    return jt.triton_call(x, w, kernel=_normalize, out_shape=jax.ShapeDtypeStruct(x.shape, jnp.float32),
                         grid=(x.size // width,), D=width, EPS=eps, HAS_WEIGHT=bool(w.ndim),
                         BLOCK=triton.next_power_of_2(width), num_warps=4, name="inference_rms")


@triton.jit
def _remove_direction(y, direction, output, D: tl.constexpr):
    row = tl.program_id(0)
    idx = row * D + tl.arange(0, D)
    x = tl.load(y + idx).to(tl.float32)
    v = tl.load(direction + idx).to(tl.float32)
    projection = tl.sum(x * v, 0) / (tl.sum(v * v, 0) + 1.e-6)
    tl.store(output + idx, x - projection * v)


def remove_direction(y, v):
    if jax.default_backend() != "gpu":
        projection = jnp.sum(y * v, axis=-1, keepdims=True) / (jnp.sum(v * v, axis=-1, keepdims=True) + 1e-6)
        return y - projection * v
    width = y.shape[-1]
    return jt.triton_call(y, v, kernel=_remove_direction, out_shape=jax.ShapeDtypeStruct(y.shape, jnp.float32),
                         grid=(y.size // width,), D=width, num_warps=2, name="inference_exclusive_attention")
