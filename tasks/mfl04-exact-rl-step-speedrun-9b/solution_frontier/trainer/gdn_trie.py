"""Chunked gated delta rule (FLA) on a prefix trie.

The stock FLA op handles independent sequences.  Here every chain of the trie is one kernel sequence that starts at
the 64-token chunk boundary at or before the chain's first node, so each row is cut into exactly the chunks it would
get on its own.  Everything that is local to a chunk runs through the stock FLA kernels once for all sequences.  Only
the recurrent state crosses sequences: a sequence starts from the fp32 state its ancestor had when entering that
chunk.  The two kernels below are FLA's state kernels (K = 128, plain layout) with that hand-over added: the forward
one stores fp32 snapshots of the state, the backward one adds the state gradients coming back from the sequences that
started from a snapshot.  Sequences are launched level by level (ancestors first; in backward, descendants first).
"""
import torch
import triton
import triton.language as tl
from fla.modules.l2norm import l2norm_fwd_kernel
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, solve_tril
from fla.ops.utils.op import exp

import fused

BT = 64
MAX_SEQ_PER_LAUNCH = 256
STATE_CFG = dict(BV=64, num_warps=4, num_stages=3)
# The state kernels get slices of the plan's index arrays (the sequences of a launch). Triton compiles a variant of a
# kernel per combination of 16-byte alignments of its pointers: not for these, whose alignment depends on the data
# (see fused.SIZES).
SLICES = ["h0_idx", "snap_idx", "cu_seqlens", "chunk_offsets"]


@triton.jit(do_not_specialize_on_alignment=SLICES)
def trie_fwd_h_kernel(k, v, w, v_new, g, h, snap, h0_idx, snap_idx, cu_seqlens, chunk_offsets,
                      H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    b_h2 = tl.zeros([64, BV], dtype=tl.float32)

    h += (boh * H + i_h).to(tl.int64) * K*V
    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    v_new += (bos * H + i_h).to(tl.int64) * V

    o_k = tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
    off1 = o_k[:, None] * V + o_v[None, :]
    off2 = off1 + 64 * V

    # initial state: the fp32 snapshot an ancestor sequence stored for this chunk (none: zeros)
    i_0 = tl.load(h0_idx + i_n).to(tl.int32)
    p_0 = snap + (tl.maximum(i_0, 0) * H + i_h).to(tl.int64) * K*V
    m_0 = m_kv & (i_0 >= 0)
    b_h1 += tl.load(p_0 + off1, mask=m_0, other=0.0)
    b_h2 += tl.load(p_0 + off2, mask=m_0, other=0.0)

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        # snapshot of the state entering this chunk, if a descendant sequence starts here
        i_s = tl.load(snap_idx + boh + i_t).to(tl.int32)
        p_s = snap + (tl.maximum(i_s, 0) * H + i_h).to(tl.int64) * K*V
        m_s = m_kv & (i_s >= 0)
        tl.store(p_s + off1, b_h1, mask=m_s)
        tl.store(p_s + off2, b_h2, mask=m_s)

        p_h1 = tl.make_block_ptr(h + i_t_int64 * H*K*V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        p_h2 = tl.make_block_ptr(h + i_t_int64 * H*K*V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
        tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (T, K), (H*K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        p_w = tl.make_block_ptr(w, (T, K), (H*K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        p_v = tl.make_block_ptr(v, (T, V), (H*V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1)) - b_v

        p_v = tl.make_block_ptr(v_new, (T, V), (H*V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        tl.store(p_v, b_v.to(p_v.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T) - 1
        m_t = (i_t * BT + tl.arange(0, BT)) < T
        b_g_last = tl.load(g + (bos * H + last_idx * H + i_h).to(tl.int64)).to(tl.float32)
        p_g = tl.make_block_ptr(g + (bos * H + i_h).to(tl.int64), (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
        b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
        b_g_last = exp(b_g_last)
        b_h1 *= b_g_last
        b_h2 *= b_g_last

        b_v = b_v.to(k.dtype.element_ty)
        p_k = tl.make_block_ptr(k, (K, T), (1, H*K), (0, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h1 += tl.dot(b_k, b_v)
        p_k = tl.make_block_ptr(k, (K, T), (1, H*K), (64, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h2 += tl.dot(b_k, b_v)


@triton.jit(do_not_specialize_on_alignment=SLICES)
def trie_bwd_dhu_kernel(q, k, w, g, dh0, do, dh, dv, dv2, dsnap, h0_idx, snap_idx, cu_seqlens, chunk_offsets, scale,
                        H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    b_dh2 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    do += (bos * H + i_h).to(tl.int64) * V
    dv += (bos * H + i_h).to(tl.int64) * V
    dv2 += (bos * H + i_h).to(tl.int64) * V
    dh += (boh * H + i_h).to(tl.int64) * K*V
    dh0 += i_nh.to(tl.int64) * K*V

    o_k = tl.arange(0, 64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_kv = (o_k[:, None] < K) & (o_v[None, :] < V)
    off1 = o_k[:, None] * V + o_v[None, :]
    off2 = off1 + 64 * V

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        # state gradient from the sequences that started from the snapshot taken after this chunk
        i_s = tl.load(snap_idx + boh + tl.minimum(i_t + 1, NT - 1)).to(tl.int32)
        p_s = dsnap + (tl.maximum(i_s, 0) * H + i_h).to(tl.int64) * K*V
        m_s = m_kv & (i_s >= 0) & (i_t + 1 < NT)
        b_dh1 += tl.load(p_s + off1, mask=m_s, other=0.0)
        b_dh2 += tl.load(p_s + off2, mask=m_s, other=0.0)

        p_dh1 = tl.make_block_ptr(dh + i_t_int64*H*K*V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        p_dh2 = tl.make_block_ptr(dh + i_t_int64*H*K*V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T) - 1
        bg_last = tl.load(g + (bos + last_idx) * H + i_h).to(tl.float32)
        p_g = tl.make_block_ptr(g + bos * H + i_h, (T,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
        bg_last_exp = exp(bg_last)
        b_g_exp = exp(b_g)

        p_dv = tl.make_block_ptr(dv, (T, V), (H*V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv2 = tl.make_block_ptr(dv2, (T, V), (H*V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do, (T, V), (H*V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1))

        p_k = tl.make_block_ptr(k, (T, K), (H*K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        p_k = tl.make_block_ptr(k, (T, K), (H*K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))

        m_t = (i_t * BT + tl.arange(0, BT)) < T
        b_dv *= tl.where(m_t, exp(bg_last - b_g), 0)[:, None]
        b_dv += tl.load(p_dv, boundary_check=(0, 1))
        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (K, T), (1, H*K), (0, i_t * BT), (64, BT), (0, 1))
        p_q = tl.make_block_ptr(q, (K, T), (1, H*K), (0, i_t * BT), (64, BT), (0, 1))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_dh1 *= bg_last_exp
        b_q = b_q * b_g_exp[None, :]
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

        p_q = tl.make_block_ptr(q, (K, T), (1, H*K), (64, i_t * BT), (64, BT), (0, 1))
        p_w = tl.make_block_ptr(w, (K, T), (1, H*K), (64, i_t * BT), (64, BT), (0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_dh2 *= bg_last_exp
        b_q = b_q * b_g_exp[None, :]
        b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    # gradient of the initial state, handed back to the sequence that stored the snapshot
    i_0 = tl.load(h0_idx + i_n).to(tl.int32)
    m_0 = m_kv & (i_0 >= 0)
    tl.store(dh0 + off1, b_dh1, mask=m_0)
    tl.store(dh0 + off2, b_dh2, mask=m_0)


def l2norm_fwd(x, eps=1e-6):
    """FLA's fused l2norm kernel (fp32 inside), called with a constant autotune key."""
    shape = x.shape
    x = x.reshape(-1, shape[-1]).contiguous()
    y = torch.empty_like(x)
    T, D = x.shape
    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    l2norm_fwd_kernel[lambda meta: (triton.cdiv(T, meta["BT"]),)](x=x, y=y, rstd=rstd, eps=eps, T=T, D=D, BD=D, NB=1)
    return y.view(shape), rstd


@triton.jit
def seg_l2norm_bwd_kernel(dy, dy2, order, off, y, rstd, dx, H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
                          REP: tl.constexpr, TWO: tl.constexpr):
    """Node i, heads [BH] of y = l2norm(x) [n, H, D]: the gradient of x for the output gradient g that is the fp32
    sum, over the kernel slots order[off[i]:off[i + 1]] of the node and the REP kernel heads h * REP + r that are
    copies of head h, of dy (TWO: + dy2) [slots, H * REP, D]; dx = (g - sum(g * y) * y) * rstd as in FLA's
    l2norm_bwd_kernel."""
    i = tl.program_id(0)
    o_h = tl.program_id(1) * BH + tl.arange(0, BH)
    o_d = tl.arange(0, D)
    m = (o_h[:, None] < H) & (o_d[None, :] < D)
    b_g = tl.zeros([BH, D], dtype=tl.float32)
    for j in range(tl.load(off + i), tl.load(off + i + 1)):
        p = tl.load(order + j).to(tl.int64) * (H * REP * D) + o_d[None, :]
        for r in tl.static_range(REP):
            c = p + (o_h[:, None] * REP + r) * D
            b_g += tl.load(dy + c, mask=m, other=0.0).to(tl.float32)
            if TWO:
                b_g += tl.load(dy2 + c, mask=m, other=0.0).to(tl.float32)
    cols = o_h[:, None] * D + o_d[None, :]
    b_y = tl.load(y + i.to(tl.int64) * (H * D) + cols, mask=m, other=0.0).to(tl.float32)
    b_r = tl.load(rstd + i.to(tl.int64) * H + o_h, mask=o_h < H, other=0.0).to(tl.float32)
    b_dx = (b_g - tl.sum(b_g * b_y, axis=1)[:, None] * b_y) * b_r[:, None]
    tl.store(dx + i.to(tl.int64) * (H * D) + cols, b_dx.to(dx.dtype.element_ty), mask=m)


def seg_l2norm_bwd(y, rstd, dy, dy2, seg, rep):
    """Backward of y = l2norm(x) [n, H, D] for the gradients dy (+ dy2) [slots, H * rep, D] of the kernel slots and
    heads (a node can have several slots, a head has rep copies), added up in fp32 (seg: fused.seg_plan of the
    slots' nodes); the result is in the dtype of y."""
    n, H, D = y.shape
    order, off, _ = seg
    dy = dy.contiguous()
    dx = torch.empty_like(y)
    BH = max(1, 1024 // D)
    seg_l2norm_bwd_kernel[(n, triton.cdiv(H, BH))](dy, dy if dy2 is None else dy2.contiguous(), order, off, y, rstd,
                                                   dx, H=H, D=D, BH=BH, REP=rep, TWO=dy2 is not None, num_warps=1)
    return dx


class GdnPlan:
    """Device-side index arrays of trie.Trie.gdn_layout()."""

    def __init__(self, layout, lev_bounds, device):
        t = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)  # noqa: E731
        self.identity = layout["identity"]
        self.src, self.own = t(layout["src"]), t(layout["own"])
        self.seg = fused.seg_plan(self.src, self.own.numel())  # the slots of every node (backward: summed per node)
        self.cu, self.ch_off = t(layout["cu"]), t(layout["ch_off"])
        self.h0_slot, self.snap_of_chunk = t(layout["h0_slot"]), t(layout["snap_of_chunk"])
        self.chunk_indices = t(layout["chunk_indices"])
        self.n_snap = int(layout["n_snap"])
        self.launches = []
        for a, b in zip(lev_bounds[:-1].tolist(), lev_bounds[1:].tolist()):
            for s in range(a, b, MAX_SEQ_PER_LAUNCH):
                self.launches.append((s, min(b, s + MAX_SEQ_PER_LAUNCH)))


def _fwd_h(k, w, u, g, plan):
    _, _, H, K = k.shape
    V = u.shape[-1]
    assert K == 128, "the state kernels are written for a key dimension of 128"
    h = k.new_empty(1, plan.chunk_indices.shape[0], H, K, V)
    v_new = torch.empty_like(u)
    snap = torch.empty(max(plan.n_snap, 1), H, K, V, dtype=torch.float32, device=k.device)
    for lo, hi in plan.launches:
        grid = (triton.cdiv(V, STATE_CFG["BV"]), (hi - lo) * H)
        trie_fwd_h_kernel[grid](k, u, w, v_new, g, h, snap, plan.h0_slot[lo:hi], plan.snap_of_chunk,
                                plan.cu[lo:hi + 1], plan.ch_off[lo:hi], H=H, K=K, V=V, BT=BT, **STATE_CFG)
    return h, v_new


def _bwd_dhu(q, k, w, g, do, dv, scale, plan):
    _, _, H, K = k.shape
    V = do.shape[-1]
    dh = q.new_empty(1, plan.chunk_indices.shape[0], H, K, V)
    dv2 = torch.empty_like(dv)
    dsnap = torch.zeros(max(plan.n_snap, 1), H, K, V, dtype=torch.float32, device=k.device)
    for lo, hi in reversed(plan.launches):
        dh0 = torch.empty(hi - lo, H, K, V, dtype=torch.float32, device=k.device)
        grid = (triton.cdiv(V, STATE_CFG["BV"]), (hi - lo) * H)
        trie_bwd_dhu_kernel[grid](q, k, w, g, dh0, do, dh, dv, dv2, dsnap, plan.h0_slot[lo:hi], plan.snap_of_chunk,
                                  plan.cu[lo:hi + 1], plan.ch_off[lo:hi], scale, H=H, K=K, V=V, BT=BT, **STATE_CFG)
        slot = plan.h0_slot[lo:hi]
        has = torch.nonzero(slot >= 0)[:, 0]
        if has.numel():
            dsnap.index_add_(0, slot[has], dh0[has])
        del dh0
    return dh, dv2


class TrieGatedDeltaRule(torch.autograd.Function):
    """o = gated_delta_rule(q, k, v, g, beta) for every trie node; q, k l2-normalised inside as in FLA.
    q, k: [n, H / rep, 128], every key head serving rep value heads (as q/k.repeat_interleave(rep, 1) in the model),
    v: [n, H, 128] (compute dtype), g: [n, H] fp32 log-decay, beta: [n, H]."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, plan, scale, rep):
        cu, ci = plan.cu, plan.chunk_indices
        qn, q_rstd = l2norm_fwd(q)
        kn, k_rstd = l2norm_fwd(k)
        q_, k_ = fused.gather_rep(qn, plan.src, rep), fused.gather_rep(kn, plan.src, rep)  # kernel slots and heads
        if plan.identity:  # the kernels read raw memory: v arrives as a strided view of the conv output
            v_, g_, b_ = v.contiguous(), g.contiguous(), beta.contiguous()
        else:
            v_, g_, b_ = (x.index_select(0, plan.src) for x in (v, g, beta))
        q_, k_, v_, g_, b_ = q_[None], k_[None], v_[None], g_[None], b_[None]
        g_ = chunk_local_cumsum(g_, chunk_size=BT, cu_seqlens=cu, chunk_indices=ci)
        A = chunk_scaled_dot_kkt_fwd(k=k_, g=g_, beta=b_, cu_seqlens=cu, output_dtype=torch.float32, chunk_indices=ci)
        A = solve_tril(A=A, cu_seqlens=cu, output_dtype=k_.dtype, chunk_indices=ci)
        w, u = recompute_w_u_fwd(k=k_, v=v_, beta=b_, A=A, g=g_, cu_seqlens=cu, chunk_indices=ci)
        h, v_new = _fwd_h(k_, w, u, g_, plan)
        del u
        o = chunk_fwd_o(q=q_, k=k_, v=v_new, h=h, g=g_, scale=scale, cu_seqlens=cu, chunk_indices=ci)[0]
        if not plan.identity:
            o = o.index_select(0, plan.own)
        ctx.save_for_backward(qn, q_rstd, kn, k_rstd, v_, g_, b_, A, w, h, v_new)
        ctx.plan, ctx.scale, ctx.rep = plan, scale, rep
        ctx.dtypes = (q.dtype, k.dtype, v.dtype, g.dtype, beta.dtype)
        return o.to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        qn, q_rstd, kn, k_rstd, v_, g_, b_, A, w, h, v_new = ctx.saved_tensors
        plan, scale, rep = ctx.plan, ctx.scale, ctx.rep
        cu, ci = plan.cu, plan.chunk_indices
        q_, k_ = fused.gather_rep(qn, plan.src, rep)[None], fused.gather_rep(kn, plan.src, rep)[None]
        if plan.identity:
            do = do.contiguous()[None]
        else:
            do = torch.zeros(v_.shape[1:], dtype=do.dtype, device=do.device).index_copy_(0, plan.own, do)[None]
        dv = chunk_bwd_dv_local(q=q_, k=k_, g=g_, do=do, scale=scale, cu_seqlens=cu, chunk_indices=ci)
        dh, dv = _bwd_dhu(q_, k_, w, g_, do, dv, scale, plan)
        dq, dk, dw, dg = chunk_bwd_dqkwg(q=q_, k=k_, v=v_new, w=w, g=g_, h=h, dv=dv, do=do, dh=dh, scale=scale,
                                         cu_seqlens=cu, chunk_indices=ci)
        del dh, do
        dk2, dv, db, dg2 = prepare_wy_repr_bwd(k=k_, v=v_, beta=b_, g=g_, A=A, dw=dw, du=dv, cu_seqlens=cu,
                                               chunk_indices=ci)
        dg.add_(dg2)
        del dg2, dw
        dg = chunk_local_cumsum(dg, chunk_size=BT, reverse=True, cu_seqlens=cu, chunk_indices=ci)
        # per node: the gradients of its own slot and of the slots that recomputed it for other sequences, added in
        # fp32 (for q and k in one pass with the sum over the copies of a head and the backward of the l2norm)
        dq = seg_l2norm_bwd(qn, q_rstd, dq[0], None, plan.seg, rep)
        dk = seg_l2norm_bwd(kn, k_rstd, dk[0], dk2[0], plan.seg, rep)
        tq, tk, tv, tg, tb = ctx.dtypes
        dv, dg, db = dv[0], dg[0], db[0]
        if not plan.identity:
            dv = fused.seg_sum(dv, plan.seg, tv)
            dg, db = fused.seg_sum(dg, plan.seg, tg), fused.seg_sum(db, plan.seg, tb)
        return dq.to(tq), dk.to(tk), dv.to(tv), dg.to(tg), db.to(tb), None, None, None


def trie_gated_delta_rule(q, k, v, g, beta, plan, rep=1):
    return TrieGatedDeltaRule.apply(q, k, v, g, beta, plan, q.shape[-1] ** -0.5, rep)
