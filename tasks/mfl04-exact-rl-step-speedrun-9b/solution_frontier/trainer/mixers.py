"""Token mixers of Qwen3.5 evaluated on a prefix trie of rows instead of on padded or separate rows.

A sub-batch is a set of rows merged into a trie (trie.py): every distinct (prefix, token) is one node, computed once.
All per-token modules (linears, norms, MLP) run on the node list [1, n, C] (the norms and the MLP gate as fused
kernels, fused.py); the three operations that mix tokens follow the tree:
  causal depthwise conv   fused.TrieConv: the window of a node is the node and its three ancestors
  gated delta rule        gdn_trie.py (FLA kernels, recurrent state handed from a chain to the chains branching off it)
  causal attention        flash-attn varlen: the queries of a chain attend to the keys/values on its root path
Gradients of shared nodes are accumulated in fp32 wherever this module adds them up itself. The decoder layers are
checkpointed (as in the stock trainer). The residual stream and its gradient are fp32 and are never rounded: a layer
adds the last products of its two branches to its input as it is. What the branches read is the input rounded to
the compute dtype (as the stock trainer's layers read their bf16 input), and this rounded input is the layer's
checkpoint: the backward pass recomputes exactly what the forward pass computed, so the gradient is taken where
the forward pass was evaluated. The recomputation skips what it can: the last product of the layer is never needed
again, and the MLP's gate/up products and the attention output are kept from the first pass as far as GPU memory
allows (CUR.keep).
"""
import math
import types

import torch
import torch.nn.functional as F
import triton
from fla.modules import fused_norm_gate as _fng
from flash_attn.flash_attn_interface import _flash_attn_varlen_backward, _flash_attn_varlen_forward

import fused
from gdn_trie import trie_gated_delta_rule

# State of the sub-batch being processed (set by the trainer around forward/backward):
#   sb         the plan.SubBatch
#   recompute  True while the mixer of a layer is being recomputed for its backward pass
#   keep       products of the first forward pass that are kept for the backward pass. Keeping only saves work: a
#              kept product is what the backward pass would compute again from the layer's checkpoint
#   keep_attn  whether the attention outputs are kept
#   keep_mlp   index of the first layer whose MLP gate/up products are kept (the last layers: their backward passes
#              come first, so their products are released first)
#   mlp_bytes  size of the kept MLP products of one layer
#   live       bytes that the backward pass of a layer is planned to allocate (gated delta net, attention layer)
#   limits     allocated bytes above which the kept products are dropped again and then recomputed (while the head
#              runs, in the backward pass of the layers)
#   buf        the tensors of allocate() that have not been used yet
CUR = types.SimpleNamespace(sb=None, recompute=False, keep={}, keep_attn=False, keep_mlp=1 << 30, mlp_bytes=0,
                            live=(0, 0), limits=(float("inf"), float("inf")), buf={})


def allocate(layers, n, dev, dtype):
    """Allocates the tensors of a sub-batch of n nodes that live from the first pass of a layer to its backward pass
    (its checkpoint and the products that are kept), before anything else of the sub-batch and in layer order.
    They then lie next to each other in the allocator's pool, below the short-lived tensors, and are released from
    the top during the backward pass. Allocated one by one between the temporaries of the forward pass they pin
    holes that later, larger allocations cannot use, and the pool grows by several GiB."""
    buf = CUR.buf = {}
    for i, layer in enumerate(layers):
        mlp = layer.mlp.gate_proj
        buf["ckpt", i] = torch.empty((n, mlp.in_features), dtype=dtype, device=dev)
        if layer.layer_type != "linear_attention" and CUR.keep_attn:
            width = layer.self_attn.q_proj.out_features // 2  # heads * head_dim
            buf["attn", i] = (torch.empty((n, width), dtype=dtype, device=dev),
                              torch.empty(n * (width // layer.self_attn.head_dim), dtype=torch.float32, device=dev))
        if i >= CUR.keep_mlp:
            buf["mlp", i] = (torch.empty((n, mlp.out_features), dtype=dtype, device=dev),
                             torch.empty((n, mlp.out_features), dtype=dtype, device=dev))


def ensure_room(dev, nbytes, limit):
    """Before allocating about nbytes: if that exceeds the memory plan (it was made from estimates), drop the kept
    products; they are then recomputed."""
    if (CUR.keep or CUR.buf) and torch.cuda.memory_allocated(dev) + nbytes > limit:
        CUR.keep.clear()
        for key in [key for key in CUR.buf if key[0] != "ckpt"]:
            del CUR.buf[key]


def _mm(a, b, dtype):
    """a @ b in the compute dtype of a and b, with the result in `dtype` (fp32: not rounded to bf16)."""
    return torch.mm(a, b) if dtype == a.dtype else torch.mm(a, b, out_dtype=dtype)


class LinearOut(torch.autograd.Function):
    """x @ w.T with the result in out_dtype: the last product of a token mixer, added to the residual stream."""

    @staticmethod
    def forward(ctx, x, w, out_dtype):
        ctx.save_for_backward(x, w)
        return _mm(x, w.t(), out_dtype)

    @staticmethod
    def backward(ctx, gy):
        x, w = ctx.saved_tensors
        gy = gy.to(x.dtype)
        return torch.mm(gy, w), torch.mm(gy.t(), x), None


for _kernel in (_fng.layer_norm_gated_fwd_kernel, _fng.layer_norm_gated_bwd_kernel):
    while not hasattr(_kernel, "params"):  # the jitted function inside the autotuner
        _kernel = _kernel.fn
    for _p in _kernel.params:  # sizes are plain integers, as FLA has them in its other kernels (see fused.SIZES)
        _p.do_not_specialize = _p.do_not_specialize or _p.name in fused.SIZES
    _kernel.device_caches.clear()


class GatedRMSNorm(torch.autograd.Function):
    """FLA's FusedRMSNormGated (rms norm * weight * silu gate), calling its kernels with a constant NB so that they
    are compiled once and not once per sequence-length bucket."""

    @staticmethod
    def forward(ctx, x, g, weight, activation, eps):
        x, g = x.contiguous(), g.contiguous()
        T, D = x.shape
        y = torch.empty_like(x)
        rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
        _fng.layer_norm_gated_fwd_kernel[lambda meta: (triton.cdiv(T, meta["BT"]),)](
            x=x, g=g, y=y, w=weight, b=None, residual=None, residual_out=None, mean=None, rstd=rstd, eps=eps,
            T=T, D=D, BD=triton.next_power_of_2(D), NB=1, ACTIVATION=activation, IS_RMS_NORM=True)
        ctx.save_for_backward(x, g, weight, rstd)
        ctx.activation = activation
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        T, D = x.shape
        NS = _fng.get_multiprocessor_count(x.device.index)
        dx, dg = torch.empty_like(x), torch.empty_like(g)
        dw = torch.empty((NS, D), dtype=torch.float32, device=x.device)
        _fng.layer_norm_gated_bwd_kernel[(NS,)](
            x=x, g=g, w=weight, b=None, y=None, dy=dy, dx=dx, dg=dg, dw=dw, db=None, dresidual=None,
            dresidual_in=None, mean=None, rstd=rstd, T=T, D=D, BS=math.ceil(T / NS), BD=triton.next_power_of_2(D),
            NB=1, ACTIVATION=ctx.activation, IS_RMS_NORM=True, STORE_DRESIDUAL=False)
        return dx, dg, dw.sum(0).to(weight.dtype), None, None


class TrieAttention(torch.autograd.Function):
    """Causal attention on the trie. q [n, Hq, D], k/v [n, Hk, D] in node order. Each chain's nodes (a contiguous
    node range) are the queries of one varlen sequence whose keys/values are the nodes on the chain's root path;
    flash-attn aligns the causal mask bottom-right, so a query at depth d sees the keys at depths <= d. Chains are
    grouped into calls of bounded key count. Gradients of keys/values shared by several chains are added in fp32."""

    @staticmethod
    def forward(ctx, q, k, v, plan, scale, key):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        kept = CUR.keep.pop(key, None) if CUR.recompute else None
        if kept is not None:  # the output and the log-sum-exps of the first pass: all that its backward needs
            out, lses = kept
            ctx.save_for_backward(q, k, v, out, *lses)
            ctx.plan, ctx.scale = plan, scale
            return out
        bufs = None if CUR.recompute else CUR.buf.pop(key, None)  # first pass: where the kept results go
        out = torch.empty_like(q) if bufs is None else bufs[0].view(q.shape)
        lses, off = [], 0
        for c in plan.calls:
            if c.idx is None:
                kk, vv = k[c.q0:c.q1], v[c.q0:c.q1]
            else:
                kk, vv = k.index_select(0, c.idx), v.index_select(0, c.idx)
            o, lse, _, _ = _flash_attn_varlen_forward(q[c.q0:c.q1], kk, vv, c.cu_q, c.cu_k, c.max_q, c.max_k,
                                                      0.0, scale, True)
            out[c.q0:c.q1] = o
            if bufs is not None and off + lse.numel() <= bufs[1].numel():
                lse, off = bufs[1][off:off + lse.numel()].view(lse.shape).copy_(lse), off + lse.numel()
            lses.append(lse)
        ctx.save_for_backward(q, k, v, out, *lses)
        ctx.plan, ctx.scale = plan, scale
        if bufs is not None:
            CUR.keep[key] = (out, lses)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, *lses = ctx.saved_tensors
        plan = ctx.plan
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        for c, lse in zip(plan.calls, lses):
            if c.idx is None:
                kk, vv = k[c.q0:c.q1], v[c.q0:c.q1]
            else:
                kk, vv = k.index_select(0, c.idx), v.index_select(0, c.idx)
            dqc = torch.empty((c.q1 - c.q0, *q.shape[1:]), dtype=q.dtype, device=q.device)
            dkk, dvv = torch.empty_like(kk), torch.empty_like(vv)
            _flash_attn_varlen_backward(dout[c.q0:c.q1], q[c.q0:c.q1], kk, vv, out[c.q0:c.q1], lse, dqc, dkk, dvv,
                                        c.cu_q, c.cu_k, c.max_q, c.max_k, 0.0, ctx.scale, True, -1, -1, 0.0, None,
                                        False, None)
            dq[c.q0:c.q1] = dqc
            if c.idx is None:
                dk[c.q0:c.q1] += dkk
                dv[c.q0:c.q1] += dvv
            else:  # the gradients of the gathered keys/values, added per node
                fused.seg_sum(dkk, c.seg, out=dk)
                fused.seg_sum(dvv, c.seg, out=dv)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None, None


class TrieEmbedding(torch.autograd.Function):
    """table[idx] in fp32 (the residual stream). The gradient is not handed to autograd: its rows are added, in
    fp32, to the rows `idx` of acc (one row per row of the table)."""

    @staticmethod
    def forward(ctx, table, idx, acc):
        ctx.idx, ctx.acc = idx, acc
        return table.index_select(0, idx).float()

    @staticmethod
    def backward(ctx, gh):
        ctx.acc.index_add_(0, ctx.idx, gh)
        return None, None, None


def rmsnorm_forward(self, x):
    """Qwen3_5RMSNorm.forward as one fused kernel (same fp32 maths, one pass); the result is in the compute dtype."""
    return fused.RMSNorm.apply(x, self.weight, self.eps)


def gdn_mixer(self, x, sb, out_dtype):
    """Qwen3_5GatedDeltaNet.forward on the node list of the current sub-batch (x [n, C])."""
    n = x.shape[0]
    mixed = fused.TrieConv.apply(self.in_proj_qkv(x), self.conv1d.weight, sb.conv)  # silu(causal conv) on the trie
    z = self.in_proj_z(x)
    b, a = self.in_proj_b(x), self.in_proj_a(x)
    q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q, k = q.reshape(n, -1, self.head_k_dim), k.reshape(n, -1, self.head_k_dim)
    v = v.reshape(n, -1, self.head_v_dim)
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    o = trie_gated_delta_rule(q, k, v, g, beta, sb.gdn, self.num_v_heads // self.num_k_heads)
    o = GatedRMSNorm.apply(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim), self.norm.weight,
                           self.norm.activation, self.norm.eps)
    return LinearOut.apply(o.reshape(n, -1), self.out_proj.weight, out_dtype)


def make_attn_mixer(M):
    def attn_mixer(self, x, position_embeddings, sb, out_dtype, key):
        """Qwen3_5Attention.forward on the node list of the current sub-batch (x [n, C])."""
        n, hd = x.shape[0], self.head_dim
        q, gate = torch.chunk(self.q_proj(x).view(n, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(n, -1)
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(x).view(n, -1, hd))
        v = self.v_proj(x).view(n, -1, hd)
        cos, sin = position_embeddings  # [n, rotary dims]
        q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
        o = TrieAttention.apply(q, k, v, sb.attn, self.scaling, key)
        return LinearOut.apply(o.reshape(n, -1) * torch.sigmoid(gate), self.o_proj.weight, out_dtype)
    return attn_mixer


def _grad(p, g):
    """Add g to the gradient of the parameter p (what autograd's accumulation does for a leaf)."""
    g = g.to(p.dtype)
    p.grad = g if p.grad is None else p.grad + g


def _silu_mul(gate, up):
    act = torch.empty_like(gate)
    N = gate.numel()
    fused.silu_mul_fwd_kernel[(triton.cdiv(N, 2048),)](gate, up, act, N, BN=2048, num_warps=4)
    return act


def make_layer(M):
    attn_mixer = make_attn_mixer(M)

    def mixer(mod, x, pe, sb):
        """The token mixer of the layer on its normalised input x [n, C] (compute dtype); fp32 result."""
        if mod.layer_type == "linear_attention":
            return gdn_mixer(mod.linear_attn, x, sb, torch.float32)
        return attn_mixer(mod.self_attn, x, pe, sb, torch.float32, ("attn", mod.layer_idx))

    def layer_pass(mod, h, pe, sb, save):
        """Qwen3_5DecoderLayer.forward on the node list of a sub-batch, without autograd: h [n, C] is the fp32
        residual stream. The two branches read it rounded to the compute dtype (hb: the mixer reads rmsnorm(hb),
        the MLP block rmsnorm(hb + mixer)); their last products are added to h itself, in fp32 and unrounded.
        With save, also returns hb, the layer's checkpoint, and keeps what the memory plan allows for the backward
        pass."""
        n1, n2, mlp = mod.input_layernorm, mod.post_attention_layernorm, mod.mlp
        hb = CUR.buf.pop(("ckpt", mod.layer_idx)) if save else torch.empty(h.shape, dtype=n1.weight.dtype,
                                                                           device=h.device)
        x = fused.rmsnorm(h, n1.weight, n1.eps, hb)  # hb = h in the compute dtype, x = rmsnorm(hb)
        hm = mixer(mod, x, pe, sb)
        x = fused.add_rmsnorm_(hb, hm, n2.weight, n2.eps, h)  # x = rmsnorm(hb + mixer(x)), hm = h + mixer(x)
        bufs = CUR.buf.pop(("mlp", mod.layer_idx), None) if save else None
        if bufs is None:
            gate, up = torch.mm(x, mlp.gate_proj.weight.t()), torch.mm(x, mlp.up_proj.weight.t())
        else:  # kept for the backward pass
            gate = torch.mm(x, mlp.gate_proj.weight.t(), out=bufs[0])
            up = torch.mm(x, mlp.up_proj.weight.t(), out=bufs[1])
            CUR.keep[("mlp", mod.layer_idx)] = bufs
        del x, bufs
        act = _silu_mul(gate, up)
        del gate, up
        hm = torch.addmm(hm, act, mlp.down_proj.weight.t(), out_dtype=torch.float32, out=hm)  # hm += MLP
        return hm, (hb if save else None)

    def layer_backward(mod, hb, pe, sb, g):
        """Backward pass of a layer from its checkpoint hb: g is the gradient of the layer's output (fp32) and
        becomes, in place, the gradient of its input; the parameter gradients are accumulated. The mixer is
        recomputed with autograd (its last product gives the input of the MLP block), the norms and the MLP block
        are differentiated by hand: no product is computed that is not needed."""
        n1, n2, mlp = mod.input_layernorm, mod.post_attention_layernorm, mod.mlp
        ensure_room(hb.device, CUR.live[mod.layer_type != "linear_attention"]
                    - (CUR.mlp_bytes if ("mlp", mod.layer_idx) in CUR.keep else 0), CUR.limits[1])
        x1 = fused.rmsnorm(hb, n1.weight, n1.eps)
        x1.requires_grad_(True)
        CUR.recompute = True
        try:
            with torch.enable_grad():
                m = mixer(mod, x1, pe, sb)
        finally:
            CUR.recompute = False
        hm = m.detach()
        x2 = fused.add_rmsnorm_(hb, hm, n2.weight, n2.eps)  # hm = hb + mixer(x1), in the storage of m
        # MLP block: down(silu(gate(x2)) * up(x2))
        wg, wu, wd = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        kept = CUR.keep.pop(("mlp", mod.layer_idx), None)
        gate, up = kept if kept is not None else (torch.mm(x2, wg.t()), torch.mm(x2, wu.t()))
        del kept
        act = _silu_mul(gate, up)
        gy = g.to(act.dtype)
        _grad(wd, torch.mm(gy.t(), act))
        torch.mm(gy, wd, out=act)  # the gradient of act, in its place
        del gy
        N = gate.numel()
        fused.silu_mul_bwd_kernel[(triton.cdiv(N, 2048),)](gate, up, act, gate, up, N, BN=2048, num_warps=4)
        del act  # gate and up now hold their gradients
        _grad(wg, torch.mm(gate.t(), x2))
        _grad(wu, torch.mm(up.t(), x2))
        del x2
        dx = torch.mm(gate, wg)
        dx.addmm_(up, wu)
        del gate, up
        _grad(n2.weight, fused.rmsnorm_bwd_acc_(hm, n2.weight, n2.eps, (dx,), g))  # g: gradient of hm
        del dx, hm
        # mixer and input norm
        torch.autograd.backward(m, g)
        del m
        _grad(n1.weight, fused.rmsnorm_bwd_acc_(hb, n1.weight, n1.eps, (x1.grad.contiguous(),), g))
        return g

    class Layer(torch.autograd.Function):
        """A decoder layer as one checkpointed node: the forward pass keeps only the layer's input (in the compute
        dtype), the backward pass recomputes what it needs from it."""

        @staticmethod
        def forward(ctx, h, mod, pe):
            ctx.args = (mod, pe, CUR.sb)
            out, ctx.hb = layer_pass(mod, h, pe, CUR.sb, True)
            return out

        @staticmethod
        def backward(ctx, g):
            mod, pe, sb = ctx.args
            hb, ctx.hb = ctx.hb, None
            return layer_backward(mod, hb, pe, sb, g.contiguous()), None, None

    def layer_forward(self, h, position_embeddings=None, attention_mask=None, **kwargs):
        if torch.is_grad_enabled() and h.requires_grad:
            return Layer.apply(h, self, position_embeddings)
        return layer_pass(self, h, position_embeddings, CUR.sb, False)[0]
    return layer_forward


def install(M, text_model):
    """Route the decoder layers of the HF Qwen3.5 text model through the trie versions of the token mixers and the
    fused kernels."""
    for i, layer in enumerate(text_model.layers):
        layer.layer_idx = i
        lins = [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]
        lins += [layer.linear_attn.out_proj] if layer.layer_type == "linear_attention" else [layer.self_attn.o_proj]
        assert all(lin.bias is None for lin in lins), "the fused products assume bias-free projections"
    M.Qwen3_5DecoderLayer.forward = make_layer(M)
    M.Qwen3_5RMSNorm.forward = rmsnorm_forward
