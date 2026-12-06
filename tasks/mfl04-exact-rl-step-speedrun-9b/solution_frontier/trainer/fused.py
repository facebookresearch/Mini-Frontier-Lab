"""Fused Triton kernels for the per-token pieces of a step: RMSNorm, the SiLU-gated MLP product, the depthwise
causal conv (+SiLU) of the gated delta net evaluated along the trie, the sums of gradient rows that belong to the
same trie node (segmented sums), and the log-softmax of the head with its gradient.

Each replaces a chain of elementwise PyTorch ops (which make one pass over memory per op and round to bf16 after
every op) by one pass: inputs are read in the compute dtype, the maths is done in fp32 and the result is rounded once.
The backward kernels recompute the cheap forward quantities instead of storing them; parameter gradients are summed
in fp32.
"""
import torch
import triton
import triton.language as tl

N_SLABS = 1056  # row slabs of the backward kernels that reduce over rows (one fp32 partial sum per slab)
# Triton compiles one variant of a kernel per combination of properties of its integer arguments ("is 1", "is a
# multiple of 16"). For row counts, which depend on the rows of a step, variants would keep turning up, and being
# compiled, in the middle of steps. The kernels gain nothing from these properties of a row count, so row counts
# are passed as plain integers and every kernel is compiled once, in the trainer's warm-up. (Element counts N and
# the vocabulary size V stay specialised: they are always multiples of 16, which lets masked loads be vectorised.)
SIZES = ["T", "BS", "n"]


# ----------------------------------------------------------------------------------------------------- RMSNorm
@triton.jit(do_not_specialize=SIZES)
def rmsnorm_fwd_kernel(x, w, y, eps, T, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    o_t = tl.program_id(0) * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m = (o_t[:, None] < T) & (o_d[None, :] < D)
    p = o_t[:, None].to(tl.int64) * D + o_d[None, :]
    b_x = tl.load(x + p, mask=m, other=0.0).to(tl.float32)
    b_w = tl.load(w + o_d, mask=o_d < D, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(b_x * b_x, axis=1) / D + eps)
    b_y = (b_x * r[:, None]) * (1.0 + b_w)[None, :]
    tl.store(y + p, b_y.to(y.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=SIZES)
def rmsnorm_bwd_kernel(x, w, dy, dx, dw, eps, T, BS, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    i_s = tl.program_id(0)
    o_d = tl.arange(0, BD)
    m_d = o_d < D
    b_w1 = 1.0 + tl.load(w + o_d, mask=m_d, other=0.0).to(tl.float32)
    b_dw = tl.zeros([BD], dtype=tl.float32)
    t0 = i_s * BS
    t1 = tl.minimum(t0 + BS, T)
    for i in range(tl.cdiv(t1 - t0, BT)):
        o_t = t0 + i * BT + tl.arange(0, BT)
        m = (o_t[:, None] < t1) & m_d[None, :]
        p = o_t[:, None].to(tl.int64) * D + o_d[None, :]
        b_x = tl.load(x + p, mask=m, other=0.0).to(tl.float32)
        b_dy = tl.load(dy + p, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(b_x * b_x, axis=1) / D + eps)
        b_xh = b_x * r[:, None]
        b_dw += tl.sum(b_dy * b_xh, axis=0)
        b_dxh = b_dy * b_w1[None, :]
        c = tl.sum(b_dxh * b_xh, axis=1) / D
        b_dx = (b_dxh - b_xh * c[:, None]) * r[:, None]
        tl.store(dx + p, b_dx.to(dx.dtype.element_ty), mask=m)
    tl.store(dw + i_s.to(tl.int64) * D + o_d, b_dw, mask=m_d)


def _rms_blocks(D):
    BD = triton.next_power_of_2(D)
    return max(1, 4096 // BD), BD


class RMSNorm(torch.autograd.Function):
    """y = x * rsqrt(mean(x^2) + eps) * (1 + w) over the last dimension (Qwen3_5RMSNorm), fp32 inside."""

    @staticmethod
    def forward(ctx, x, w, eps):
        shape, D = x.shape, x.shape[-1]
        x = x.reshape(-1, D).contiguous()
        y = torch.empty(x.shape, dtype=w.dtype, device=x.device)  # x may be the fp32 residual stream
        T = x.shape[0]
        BT, BD = _rms_blocks(D)
        rmsnorm_fwd_kernel[(triton.cdiv(T, BT),)](x, w, y, eps, T, D=D, BT=BT, BD=BD, num_warps=4)
        ctx.save_for_backward(x, w)
        ctx.eps, ctx.shape = eps, shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        T, D = x.shape
        dy = dy.reshape(T, D).contiguous()
        dx = torch.empty_like(x)
        BT, BD = _rms_blocks(D)
        BS = max(BT, triton.cdiv(triton.cdiv(T, N_SLABS), BT) * BT)
        NS = triton.cdiv(T, BS)
        dw = torch.empty(NS, D, dtype=torch.float32, device=x.device)
        rmsnorm_bwd_kernel[(NS,)](x, w, dy, dx, dw, ctx.eps, T, BS, D=D, BT=BT, BD=BD, num_warps=4)
        return dx.view(ctx.shape), dw.sum(0).to(w.dtype), None


# ------------------------------------------------------------------- RMSNorm of the residual stream, without autograd
@triton.jit(do_not_specialize=SIZES)
def rmsnorm_copy_fwd_kernel(x, w, y, xc, eps, T, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    """xc = x rounded to the dtype of xc (the layer's checkpoint) and y = rmsnorm(xc), in one pass."""
    o_t = tl.program_id(0) * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m = (o_t[:, None] < T) & (o_d[None, :] < D)
    p = o_t[:, None].to(tl.int64) * D + o_d[None, :]
    b_x = tl.load(x + p, mask=m, other=0.0).to(xc.dtype.element_ty)
    tl.store(xc + p, b_x, mask=m)
    b_x = b_x.to(tl.float32)
    b_w = tl.load(w + o_d, mask=o_d < D, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(b_x * b_x, axis=1) / D + eps)
    b_y = (b_x * r[:, None]) * (1.0 + b_w)[None, :]
    tl.store(y + p, b_y.to(y.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=SIZES)
def add_rmsnorm_fwd_kernel(a, b, w, y, a0, eps, T, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
                           EXACT: tl.constexpr):
    """y = rmsnorm(a + b) and b <- a + b (fp32, in place), in one pass. With EXACT, a is a0 rounded to the compute
    dtype and b <- a0 + b instead: the norm reads the sum with the rounded a, the sum that is kept has the exact a0."""
    o_t = tl.program_id(0) * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m = (o_t[:, None] < T) & (o_d[None, :] < D)
    p = o_t[:, None].to(tl.int64) * D + o_d[None, :]
    b_b = tl.load(b + p, mask=m, other=0.0).to(tl.float32)
    b_x = tl.load(a + p, mask=m, other=0.0).to(tl.float32) + b_b
    if EXACT:
        tl.store(b + p, (tl.load(a0 + p, mask=m, other=0.0).to(tl.float32) + b_b).to(b.dtype.element_ty), mask=m)
    else:
        tl.store(b + p, b_x.to(b.dtype.element_ty), mask=m)
    b_w = tl.load(w + o_d, mask=o_d < D, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(b_x * b_x, axis=1) / D + eps)
    b_y = (b_x * r[:, None]) * (1.0 + b_w)[None, :]
    tl.store(y + p, b_y.to(y.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=SIZES)
def rmsnorm_bwd_acc_kernel(x, w, dy, dy2, g, dw, eps, T, BS, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
                           TWO: tl.constexpr):
    """g <- g + (d rmsnorm(x) / d x)^T (dy [+ dy2]) (fp32, in place); dw: the weight gradient per row slab."""
    i_s = tl.program_id(0)
    o_d = tl.arange(0, BD)
    m_d = o_d < D
    b_w1 = 1.0 + tl.load(w + o_d, mask=m_d, other=0.0).to(tl.float32)
    b_dw = tl.zeros([BD], dtype=tl.float32)
    t0 = i_s * BS
    t1 = tl.minimum(t0 + BS, T)
    for i in range(tl.cdiv(t1 - t0, BT)):
        o_t = t0 + i * BT + tl.arange(0, BT)
        m = (o_t[:, None] < t1) & m_d[None, :]
        p = o_t[:, None].to(tl.int64) * D + o_d[None, :]
        b_x = tl.load(x + p, mask=m, other=0.0).to(tl.float32)
        b_dy = tl.load(dy + p, mask=m, other=0.0).to(tl.float32)
        if TWO:
            b_dy += tl.load(dy2 + p, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(b_x * b_x, axis=1) / D + eps)
        b_xh = b_x * r[:, None]
        b_dw += tl.sum(b_dy * b_xh, axis=0)
        b_dxh = b_dy * b_w1[None, :]
        c = tl.sum(b_dxh * b_xh, axis=1) / D
        b_dx = (b_dxh - b_xh * c[:, None]) * r[:, None]
        b_g = tl.load(g + p, mask=m, other=0.0).to(tl.float32)
        tl.store(g + p, (b_g + b_dx).to(g.dtype.element_ty), mask=m)
    tl.store(dw + i_s.to(tl.int64) * D + o_d, b_dw, mask=m_d)


def rmsnorm(x, w, eps, copy=None):
    """rmsnorm(x) [T, D] in the dtype of w. With copy [T, D]: x is rounded to the dtype of copy and written to it,
    and the result is the norm of that rounded x (in the same pass)."""
    T, D = x.shape
    BT, BD = _rms_blocks(D)
    y = torch.empty((T, D), dtype=w.dtype, device=x.device)
    if copy is None:
        rmsnorm_fwd_kernel[(triton.cdiv(T, BT),)](x, w, y, eps, T, D=D, BT=BT, BD=BD, num_warps=4)
    else:
        rmsnorm_copy_fwd_kernel[(triton.cdiv(T, BT),)](x, w, y, copy, eps, T, D=D, BT=BT, BD=BD, num_warps=4)
    return y


def add_rmsnorm_(a, b, w, eps, a0=None):
    """rmsnorm(a + b) in the dtype of w; b (fp32) becomes the sum a + b. With a0, of which a is the rounding to the
    compute dtype, b becomes a0 + b instead (the result is still the norm of a + b)."""
    T, D = b.shape
    BT, BD = _rms_blocks(D)
    y = torch.empty((T, D), dtype=w.dtype, device=b.device)
    add_rmsnorm_fwd_kernel[(triton.cdiv(T, BT),)](a, b, w, y, a if a0 is None else a0, eps, T, D=D, BT=BT, BD=BD,
                                                  EXACT=a0 is not None, num_warps=4)
    return y


def rmsnorm_bwd_acc_(x, w, eps, dys, g):
    """Backward of y = rmsnorm(x): adds the gradient of x to g (fp32, in place) for the output gradient sum(dys)
    and returns the gradient of w (fp32 [D])."""
    T, D = x.shape
    BT, BD = _rms_blocks(D)
    BS = max(BT, triton.cdiv(triton.cdiv(T, N_SLABS), BT) * BT)
    NS = triton.cdiv(T, BS)
    dw = torch.empty(NS, D, dtype=torch.float32, device=x.device)
    rmsnorm_bwd_acc_kernel[(NS,)](x, w, dys[0], dys[-1], g, dw, eps, T, BS, D=D, BT=BT, BD=BD, TWO=len(dys) == 2,
                                  num_warps=4)
    return dw.sum(0)


# ----------------------------------------------------------------------------------------------------- silu(a) * b
@triton.jit
def silu_mul_fwd_kernel(a, b, y, N, BN: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    m = o < N
    b_a = tl.load(a + o, mask=m, other=0.0).to(tl.float32)
    b_b = tl.load(b + o, mask=m, other=0.0).to(tl.float32)
    tl.store(y + o, (b_a * tl.sigmoid(b_a) * b_b).to(y.dtype.element_ty), mask=m)


@triton.jit
def silu_mul_bwd_kernel(a, b, dy, da, db, N, BN: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    m = o < N
    b_a = tl.load(a + o, mask=m, other=0.0).to(tl.float32)
    b_b = tl.load(b + o, mask=m, other=0.0).to(tl.float32)
    b_dy = tl.load(dy + o, mask=m, other=0.0).to(tl.float32)
    sig = tl.sigmoid(b_a)
    tl.store(da + o, (b_dy * b_b * (sig * (1.0 + b_a * (1.0 - sig)))).to(da.dtype.element_ty), mask=m)
    tl.store(db + o, (b_dy * (b_a * sig)).to(db.dtype.element_ty), mask=m)


class SiluMul(torch.autograd.Function):
    """silu(a) * b (the gate of Qwen3_5MLP), fp32 inside."""
    BN = 2048

    @staticmethod
    def forward(ctx, a, b):
        a, b = a.contiguous(), b.contiguous()
        y = torch.empty_like(a)
        N = a.numel()
        silu_mul_fwd_kernel[(triton.cdiv(N, SiluMul.BN),)](a, b, y, N, BN=SiluMul.BN, num_warps=4)
        ctx.save_for_backward(a, b)
        return y

    @staticmethod
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        dy = dy.contiguous()
        da, db = torch.empty_like(a), torch.empty_like(b)
        N = a.numel()
        silu_mul_bwd_kernel[(triton.cdiv(N, SiluMul.BN),)](a, b, dy, da, db, N, BN=SiluMul.BN, num_warps=4)
        return da, db


# ----------------------------------------------------------------------------------------------------- trie conv
@triton.jit(do_not_specialize=SIZES)
def trie_conv_fwd_kernel(x, w, a1, a2, a3, y, n, C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    o_t = tl.program_id(0) * BT + tl.arange(0, BT)
    o_c = tl.program_id(1) * BC + tl.arange(0, BC)
    m_t = o_t < n
    m_c = (o_c < C)[None, :]
    i1 = tl.load(a1 + o_t, mask=m_t, other=-1)
    i2 = tl.load(a2 + o_t, mask=m_t, other=-1)
    i3 = tl.load(a3 + o_t, mask=m_t, other=-1)
    p_w = w + o_c * 4
    c0 = o_c[None, :]
    s = tl.load(x + o_t[:, None].to(tl.int64) * C + c0, mask=m_t[:, None] & m_c, other=0.0).to(tl.float32) \
        * tl.load(p_w + 3, mask=o_c < C, other=0.0).to(tl.float32)[None, :]
    s += tl.load(x + i1[:, None].to(tl.int64) * C + c0, mask=(i1 >= 0)[:, None] & m_c, other=0.0).to(tl.float32) \
        * tl.load(p_w + 2, mask=o_c < C, other=0.0).to(tl.float32)[None, :]
    s += tl.load(x + i2[:, None].to(tl.int64) * C + c0, mask=(i2 >= 0)[:, None] & m_c, other=0.0).to(tl.float32) \
        * tl.load(p_w + 1, mask=o_c < C, other=0.0).to(tl.float32)[None, :]
    s += tl.load(x + i3[:, None].to(tl.int64) * C + c0, mask=(i3 >= 0)[:, None] & m_c, other=0.0).to(tl.float32) \
        * tl.load(p_w, mask=o_c < C, other=0.0).to(tl.float32)[None, :]
    tl.store(y + o_t[:, None].to(tl.int64) * C + c0, (s * tl.sigmoid(s)).to(y.dtype.element_ty),
             mask=m_t[:, None] & m_c)


@triton.jit(do_not_specialize=SIZES)
def trie_conv_bwd_ds_kernel(x, w, a1, a2, a3, dy, ds, dw, n, BS,
                            C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """ds = dy * silu'(s) (fp32) and the per-slab partial sums of dw[c, j] = sum_i ds[i, c] * x[anc_{3-j}(i), c]."""
    i_s = tl.program_id(0)
    o_c = tl.program_id(1) * BC + tl.arange(0, BC)
    m_c1 = o_c < C
    m_c = m_c1[None, :]
    c0 = o_c[None, :]
    p_w = w + o_c * 4
    w0 = tl.load(p_w, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    w1 = tl.load(p_w + 1, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    w2 = tl.load(p_w + 2, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    w3 = tl.load(p_w + 3, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    g0 = tl.zeros([BC], dtype=tl.float32)
    g1 = tl.zeros([BC], dtype=tl.float32)
    g2 = tl.zeros([BC], dtype=tl.float32)
    g3 = tl.zeros([BC], dtype=tl.float32)
    t0 = i_s * BS
    t1 = tl.minimum(t0 + BS, n)
    for i in range(tl.cdiv(t1 - t0, BT)):
        o_t = t0 + i * BT + tl.arange(0, BT)
        m_t = o_t < t1
        i1 = tl.load(a1 + o_t, mask=m_t, other=-1)
        i2 = tl.load(a2 + o_t, mask=m_t, other=-1)
        i3 = tl.load(a3 + o_t, mask=m_t, other=-1)
        m = m_t[:, None] & m_c
        p = o_t[:, None].to(tl.int64) * C + c0
        x0 = tl.load(x + p, mask=m, other=0.0).to(tl.float32)
        x1 = tl.load(x + i1[:, None].to(tl.int64) * C + c0, mask=(i1 >= 0)[:, None] & m_c, other=0.0).to(tl.float32)
        x2 = tl.load(x + i2[:, None].to(tl.int64) * C + c0, mask=(i2 >= 0)[:, None] & m_c, other=0.0).to(tl.float32)
        x3 = tl.load(x + i3[:, None].to(tl.int64) * C + c0, mask=(i3 >= 0)[:, None] & m_c, other=0.0).to(tl.float32)
        s = x0 * w3
        s += x1 * w2
        s += x2 * w1
        s += x3 * w0
        sig = tl.sigmoid(s)
        b_ds = tl.load(dy + p, mask=m, other=0.0).to(tl.float32) * (sig * (1.0 + s * (1.0 - sig)))
        tl.store(ds + p, b_ds, mask=m)
        g3 += tl.sum(b_ds * x0, axis=0)
        g2 += tl.sum(b_ds * x1, axis=0)
        g1 += tl.sum(b_ds * x2, axis=0)
        g0 += tl.sum(b_ds * x3, axis=0)
    p_dw = dw + (i_s.to(tl.int64) * C + o_c) * 4
    tl.store(p_dw, g0, mask=m_c1)
    tl.store(p_dw + 1, g1, mask=m_c1)
    tl.store(p_dw + 2, g2, mask=m_c1)
    tl.store(p_dw + 3, g3, mask=m_c1)


@triton.jit(do_not_specialize=SIZES)
def trie_conv_bwd_dx_kernel(ds, w, rem, dx, n, C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """dx[m] = sum_t w[:, 3 - t] * ds[m + t] over the t <= rem[m] following nodes of m's chain."""
    o_t = tl.program_id(0) * BT + tl.arange(0, BT)
    o_c = tl.program_id(1) * BC + tl.arange(0, BC)
    m_t = o_t < n
    m_c1 = o_c < C
    m_c = m_c1[None, :]
    c0 = o_c[None, :]
    p_w = w + o_c * 4
    r = tl.load(rem + o_t, mask=m_t, other=0)
    p = o_t[:, None].to(tl.int64) * C + c0
    b = tl.load(ds + p, mask=m_t[:, None] & m_c, other=0.0) * tl.load(p_w + 3, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    b += tl.load(ds + p + C, mask=(m_t & (r >= 1))[:, None] & m_c, other=0.0) \
        * tl.load(p_w + 2, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    b += tl.load(ds + p + 2 * C, mask=(m_t & (r >= 2))[:, None] & m_c, other=0.0) \
        * tl.load(p_w + 1, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    b += tl.load(ds + p + 3 * C, mask=(m_t & (r >= 3))[:, None] & m_c, other=0.0) \
        * tl.load(p_w, mask=m_c1, other=0.0).to(tl.float32)[None, :]
    tl.store(dx + p, b.to(dx.dtype.element_ty), mask=m_t[:, None] & m_c)


class TrieConv(torch.autograd.Function):
    """silu(depthwise causal conv, kernel 4) along the trie: the window of a node is the node and its three
    ancestors (x: [n, C] over the nodes, w: [C, 1, 4] as in nn.Conv1d). plan: a1, a2, a3 (ancestor ids, -1: none),
    rem (following nodes in the same chain, clamped to 3) and the cross-chain windows fix_* (see plan.SubBatch)."""
    BT, BC = 16, 256

    @staticmethod
    def forward(ctx, x, w, plan):
        x = x.contiguous()
        n, C = x.shape
        y = torch.empty_like(x)
        grid = (triton.cdiv(n, TrieConv.BT), triton.cdiv(C, TrieConv.BC))
        trie_conv_fwd_kernel[grid](x, w, plan.a1, plan.a2, plan.a3, y, n, C=C, BT=TrieConv.BT, BC=TrieConv.BC,
                                   num_warps=4)
        ctx.save_for_backward(x, w)
        ctx.plan = plan
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        plan = ctx.plan
        n, C = x.shape
        BT, BC = TrieConv.BT, TrieConv.BC
        dy = dy.contiguous()
        ds = torch.empty(n, C, dtype=torch.float32, device=x.device)
        BS = max(BT, triton.cdiv(triton.cdiv(n, 264), BT) * BT)
        NS = triton.cdiv(n, BS)
        dw = torch.empty(NS, C, 4, dtype=torch.float32, device=x.device)
        trie_conv_bwd_ds_kernel[(NS, triton.cdiv(C, BC))](x, w, plan.a1, plan.a2, plan.a3, dy, ds, dw, n, BS,
                                                          C=C, BT=BT, BC=BC, num_warps=4)
        dx = torch.empty_like(x)
        trie_conv_bwd_dx_kernel[(triton.cdiv(n, BT), triton.cdiv(C, BC))](ds, w, plan.rem, dx, n, C=C, BT=BT, BC=BC,
                                                                          num_warps=4)
        if plan.fix_tgt.numel():  # nodes that are also in the window of nodes of other chains: redo them in fp32
            wf = w.float()[:, 0]  # [C, 4]
            tgt = plan.fix_tgt
            acc = torch.zeros(tgt.shape[0], C, dtype=torch.float32, device=x.device)
            rem = plan.rem.index_select(0, tgt)
            for t in range(4):
                rows = ds.index_select(0, (tgt + t).clamp_(max=n - 1)) * wf[:, 3 - t]
                acc += rows * (rem >= t)[:, None] if t else rows
            for t in range(1, 4):
                node, slot = plan.fix_node[t - 1], plan.fix_slot[t - 1]
                if node.numel():
                    acc.index_add_(0, slot, ds.index_select(0, node) * wf[:, 3 - t])
            dx.index_copy_(0, tgt, acc.to(dx.dtype))
        return dx, dw.sum(0).view(C, 1, 4).to(w.dtype), None


# ------------------------------------------------------------------------------------------- segmented sums
@triton.jit
def seg_sum_kernel(x, order, off, ids, y, W: tl.constexpr, BW: tl.constexpr, IDS: tl.constexpr, ACC: tl.constexpr):
    """Segment i: the sum in fp32 of the rows order[off[i]:off[i + 1]] of x [m, W], written to row i of y (IDS: to
    row ids[i]; ACC: added to what the row holds) in the dtype of y."""
    i = tl.program_id(0)
    o_w = tl.program_id(1) * BW + tl.arange(0, BW)
    m = o_w < W
    acc = tl.zeros([BW], dtype=tl.float32)
    for j in range(tl.load(off + i), tl.load(off + i + 1)):
        r = tl.load(order + j).to(tl.int64)
        acc += tl.load(x + r * W + o_w, mask=m, other=0.0).to(tl.float32)
    row = i
    if IDS:
        row = tl.load(ids + i)
    p = y + row.to(tl.int64) * W + o_w
    if ACC:
        acc += tl.load(p, mask=m, other=0.0).to(tl.float32)
    tl.store(p, acc.to(y.dtype.element_ty), mask=m)


def seg_plan(idx, n=None):
    """Index arrays for seg_sum of rows that are to be added up by their target idx [m] (the row of x at position j
    goes to row idx[j]): (order, off, ids), all int32. With n: one segment per target 0..n-1 (ids is None), else
    one per distinct target (ids). The rows of a segment are added in their order in x."""
    srt, order = torch.sort(idx, stable=True)
    if n is None:
        ids, counts = torch.unique_consecutive(srt, return_counts=True)
        ids = ids.int()
    else:
        ids, counts = None, torch.bincount(idx, minlength=n)
    off = torch.zeros(counts.numel() + 1, dtype=torch.int32, device=idx.device)
    off[1:] = counts.cumsum(0)
    return order.int(), off, ids


def seg_sum(x, plan, dtype=None, out=None):
    """The rows of x [m, ...] added up by target (plan: seg_plan of their targets), in fp32. Without out: a new
    tensor [n, ...] in dtype with one row per target; with out [n, ...]: the sums are added to their rows of out."""
    order, off, ids = plan
    x = x.contiguous()
    W = x[0].numel()
    BW = min(1024, triton.next_power_of_2(W))
    y = torch.empty((off.numel() - 1, *x.shape[1:]), dtype=dtype, device=x.device) if out is None else out
    seg_sum_kernel[(off.numel() - 1, triton.cdiv(W, BW))](x, order, off, off if ids is None else ids, y, W=W, BW=BW,
                                                         IDS=ids is not None, ACC=out is not None, num_warps=1)
    return y


@triton.jit
def gather_rep_kernel(x, idx, y, H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr, REP: tl.constexpr):
    """y[i, h * REP + r] = x[idx[i], h] for r < REP (x [n, H, D], y [m, H * REP, D])."""
    i = tl.program_id(0)
    o_h = tl.program_id(1) * BH + tl.arange(0, BH)
    o_d = tl.arange(0, D)
    m = (o_h[:, None] < H) & (o_d[None, :] < D)
    b = tl.load(x + tl.load(idx + i).to(tl.int64) * (H * D) + o_h[:, None] * D + o_d[None, :], mask=m, other=0.0)
    p = y + i.to(tl.int64) * (H * REP * D) + o_d[None, :]
    for r in tl.static_range(REP):
        tl.store(p + (o_h[:, None] * REP + r) * D, b, mask=m)


def gather_rep(x, idx, rep):
    """x[idx].repeat_interleave(rep, dim=1) for x [n, H, D] in one pass: rows gathered, heads repeated."""
    n, H, D = x.shape
    y = torch.empty((idx.numel(), H * rep, D), dtype=x.dtype, device=x.device)
    BH = max(1, 1024 // D)
    gather_rep_kernel[(idx.numel(), triton.cdiv(H, BH))](x, idx, y, H=H, D=D, BH=BH, REP=rep, num_warps=1)
    return y


# ------------------------------------------------------------------------------------------- log-prob head
@triton.jit
def lse_slice_kernel(x, tgt, out, V, BV: tl.constexpr):
    """Row r of the fp32 logits x [B, V] of a slice of the vocabulary: out[r, 0] = logsumexp(x[r]) (one pass,
    running maximum) and out[r, 1] = x[r, tgt[r]] if the target is a column of the slice (0 <= tgt[r] < V), else 0."""
    r = tl.program_id(0)
    row = x + r.to(tl.int64) * V
    m = float("-inf")
    s = 0.0
    for j in range(0, V, BV):
        o = j + tl.arange(0, BV)
        b = tl.load(row + o, mask=o < V, other=float("-inf"))
        m_new = tl.maximum(m, tl.max(b, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(b - m_new), axis=0)
        m = m_new
    tl.store(out + 2 * r, m + tl.log(s))
    t = tl.load(tgt + r)
    inside = (t >= 0) & (t < V)
    x_t = tl.load(row + tl.minimum(tl.maximum(t, 0), V - 1))
    tl.store(out + 2 * r + 1, tl.where(inside, x_t, 0.0))


@triton.jit
def head_grad_kernel(x, tgt, lse, coef, y, V, BV: tl.constexpr):
    """y[r, j] = coef[r] * ((j == tgt[r]) - exp(x[r, j] - lse[r])): the gradient of coef[r] * (x[r, tgt[r]] - lse[r])
    with respect to the logits x [B, V], rounded to the dtype of y. x may be a slice of the vocabulary and lse the
    logsumexp over all of it; a target outside the slice (tgt[r] < 0 or >= V) is no column of it."""
    r = tl.program_id(0)
    o = tl.program_id(1) * BV + tl.arange(0, BV)
    m = o < V
    p = r.to(tl.int64) * V + o
    b = tl.load(x + p, mask=m, other=float("-inf"))
    t = tl.load(tgt + r)
    g = tl.where(o == t, 1.0, 0.0) - tl.exp(b - tl.load(lse + r))
    tl.store(y + p, (g * tl.load(coef + r)).to(y.dtype.element_ty), mask=m)


def lse_slice(x, tgt):
    """[B, 2]: per row of the fp32 logits x [B, V] of a slice of the vocabulary, logsumexp(x) and the logit of the
    target tgt (a column of the slice; 0 if it is not one of them)."""
    B, V = x.shape
    out = torch.empty((B, 2), dtype=torch.float32, device=x.device)
    lse_slice_kernel[(B,)](x, tgt, out, V, BV=4096, num_warps=4)
    return out


def head_grad(x, tgt, lse, coef, dtype):
    B, V = x.shape
    y = torch.empty((B, V), dtype=dtype, device=x.device)
    head_grad_kernel[(B, triton.cdiv(V, 4096))](x, tgt, lse, coef, y, V, BV=4096, num_warps=4)
    return y
