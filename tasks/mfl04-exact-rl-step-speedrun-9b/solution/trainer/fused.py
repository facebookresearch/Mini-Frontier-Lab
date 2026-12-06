"""Final RMS normalization and segmented adjoints,
and the vocabulary slice log-sum-exp and logit gradient."""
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
