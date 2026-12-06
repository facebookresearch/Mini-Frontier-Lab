"""Qwen decoder layers on a prefix trie. Each layer has a single autograd node:
the forward pass builds its normalized-operand checkpoints, and the backward
pass replays the token mixer and differentiates the two residual branches.
FSDP2 still controls unsharding, resharding and reduction of the layer parameters."""
import types

import torch
from flash_attn.flash_attn_interface import _flash_attn_varlen_backward

import fused
import flat_bank
import branch
import kvshare
import normcp
import gated_mm
import hopper_attn
import tree_attn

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
CUR = types.SimpleNamespace(second=0,spill=None,sb=None, recompute=False, keep={}, keep_attn=False, keep_mlp=1 << 30, mlp_bytes=0,
                            limits=(float("inf"), float("inf")), buf={})


def allocate(layers, n, dev, dtype):
    """Allocates the tensors of a sub-batch of n nodes that live from the first pass of a layer to its backward pass
    (its checkpoint and the products that are kept), before anything else of the sub-batch and in layer order.
    They then lie next to each other in the allocator's pool, below the short-lived tensors, and are released from
    the top during the backward pass. Allocated one by one between the temporaries of the forward pass they pin
    holes that later, larger allocations cannot use, and the pool grows by several GiB."""
    buf = CUR.buf = {}
    for i, layer in enumerate(layers):
        mlp = layer.mlp.gate_up
        idx=CUR.sb.readout if layer.final else CUR.sb.owned
        nq=len(idx) if idx is not None else n
        for which in ((1,2) if i>=CUR.second else (1,)):
            rows=(nq if kvshare.use(layer,CUR.sb) else n) if which==1 else nq
            if which==1 and CUR.spill is not None and i<CUR.spill.count:continue
            buf["ckpt",i,which]=normcp.alloc(rows,mlp.in_features,dev)
        if layer.layer_type != "linear_attention" and CUR.keep_attn:
            width = layer.self_attn.o_proj.in_features  # heads * head_dim
            buf["attn", i] = (torch.empty((nq, width), dtype=dtype, device=dev),
                              torch.empty(nq * (width // layer.self_attn.head_dim), dtype=torch.float32, device=dev))
        if i >= CUR.keep_mlp:
            buf["mlp", i] = torch.empty((nq, mlp.out_features), dtype=dtype, device=dev)


def ensure_room(dev, nbytes, limit):
    """Before allocating about nbytes: if that exceeds the memory plan (it was made from estimates), drop the kept
    products; they are then recomputed."""
    if (CUR.keep or CUR.buf) and torch.cuda.memory_allocated(dev) + nbytes > limit:
        CUR.keep.clear()
        for key in [key for key in CUR.buf if key[0] != "ckpt"]:
            del CUR.buf[key]


class TrieAttention(torch.autograd.Function):
    """Attention under an exact tree-causal mask. With the sparse layout, each key
    identifies its interval of descendant queries. The varlen fallback instead
    supplies each chain with all keys along its root path. Forward outputs and
    LSEs can be reused by the attention backward."""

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
        if plan.sparse is not None:
            n,h,_ = q.shape
            lse = bufs[1].view(h,n) if bufs is not None else torch.empty((h,n),dtype=torch.float32,device=q.device)
            lses.append(tree_attn.forward(q,k,v,out,lse,plan.sparse,scale))
        else:
            for c in plan.calls:
                if c.idx is None:
                    kk, vv = k[c.q0:c.q1], v[c.q0:c.q1]
                else:
                    kk, vv = k.index_select(0, c.idx), v.index_select(0, c.idx)
                lse = hopper_attn.forward(q[c.q0:c.q1], kk, vv, c, scale, out[c.q0:c.q1])
                if bufs is not None:
                    lse, off = bufs[1][off:off+lse.numel()].view(lse.shape).copy_(lse), off+lse.numel()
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
        if plan.sparse is not None:
            dq,dk,dv = tree_attn.backward(q,k,v,out,dout,lses[0],plan.sparse,ctx.scale)
            return dq,dk,dv,None,None,None
        dq = torch.empty_like(q)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        for c, lse in zip(plan.calls, lses):
            if c.idx is None:
                kk, vv = k[c.q0:c.q1], v[c.q0:c.q1]
            else:
                kk, vv = k.index_select(0, c.idx), v.index_select(0, c.idx)
            dqc = dq[c.q0:c.q1]
            dkk, dvv = torch.empty_like(kk), torch.empty_like(vv)
            _flash_attn_varlen_backward(dout[c.q0:c.q1], q[c.q0:c.q1], kk, vv, out[c.q0:c.q1], lse, dqc, dkk, dvv,
                                        c.cu_q, c.cu_k, c.max_q, c.max_k, 0.0, ctx.scale, True, -1, -1, 0.0, None,
                                        False, None)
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


def _grad(p, g):
    """Add g to the gradient of the parameter p (what autograd's accumulation does for a leaf)."""
    flat_bank.add(p,g)


def make_layer(M):

    def mixer(mod, x, pe, sb,sc):
        """The token mixer of the layer on its normalised input x [n, C] (compute dtype); fp32 result."""
        return branch.fwd(mod,x,pe,sb,TrieAttention,CUR.recompute,sc)

    def layer_pass(mod, h, pe, sb, save):
        """Advance the fp32 residual on the owned nodes (prediction sources in the
        final layer). Save the operands and optional products requested by the memory plan."""
        n1, n2, mlp = mod.input_layernorm, mod.post_attention_layernorm, mod.mlp
        halo=sb.halo if not mod.final else None
        if kvshare.use(mod,sb):halo=None
        CUR.save_ghost=save
        spill=CUR.spill if save and CUR.spill is not None and mod.layer_idx<CUR.spill.count else None
        ck1=(spill.produce(mod.layer_idx) if spill is not None else CUR.buf.pop(("ckpt",mod.layer_idx,1)) if save else
             normcp.alloc(len(h) if halo is None else sb.n,h.shape[1],h.device))
        ck2=CUR.buf.pop(("ckpt",mod.layer_idx,2),None) if save else None
        delay=mod.layer_type!="linear_attention" or branch.split_gdn.use(mod,sb)
        x,sc=normcp.forward(h,None,n1.weight,n1.eps,ck1,halo,delay)
        hm=mixer(mod,x,pe,sb,sc)
        if spill is not None:spill.save(mod.layer_idx)
        idx=sb.readout if mod.final else None
        x,sc2=normcp.middle(h,hm,ck1,n1.weight,n2.weight,n2.eps,ck2,idx)
        del h
        bufs = CUR.buf.pop(("mlp", mod.layer_idx), None) if save else None
        act = gated_mm.forward(x, mlp.gate_up.weight, bufs,sc2)
        if bufs is not None:
            CUR.keep[("mlp", mod.layer_idx)] = bufs
        del x, bufs
        hm = torch.addmm(hm, act, mlp.down_proj.weight.t(), out_dtype=torch.float32, out=hm)  # hm += MLP
        return hm, (ck1 if spill is None else None,ck2)

    def layer_backward(mod, hb, pe, sb, g):
        """Differentiate the MLP and mixer from their checkpoints. Exchange the
        adjoints of remote prefix reads, then add the norm adjoint to the residual gradient."""
        n1, n2, mlp = mod.input_layernorm, mod.post_attention_layernorm, mod.mlp
        ck1,ck2=hb
        if ck1 is None:ck1=CUR.spill.restore(mod.layer_idx)
        live=getattr(CUR,'layer_live',None)
        if live is not None:
            needed=live[mod.layer_idx]-(CUR.layer_mlp[mod.layer_idx] if ("mlp",mod.layer_idx) in CUR.keep else 0)
            ensure_room(g.device,needed,CUR.limits[1])
        idx=sb.readout if mod.final else None
        halo=sb.halo if not mod.final else None
        tape=None
        def replay():
            x1=normcp.read(ck1,n1.weight,n1.eps,halo)
            CUR.recompute=True
            try:return mixer(mod,x1,pe,sb,ck1[2])
            finally:CUR.recompute=False
        if ck2 is None:
            tape=replay()
            m=branch.product(mod,tape)
            ck2=normcp.alloc(*m.shape,m.device)
            x2,_=normcp.middle(None,m,ck1,n1.weight,n2.weight,n2.eps,ck2,idx)
            del m
        else:x2=normcp.read(ck2,n2.weight,n2.eps)
        # MLP block: down(silu(gate(x2)) * up(x2))
        wi, wd = mlp.gate_up.weight, mlp.down_proj.weight
        pre = CUR.keep.pop(("mlp", mod.layer_idx), None)
        if pre is None:
            pre=x2.new_empty(len(x2),len(wi))
            gated_mm.replay(x2,wi,pre,ck2[2])
        gy = g.to(pre.dtype)
        act = gated_mm.backward(gy, wd, pre,ck2[2])
        flat_bank.matgrad(wd,gy.T,act)
        del gy, act
        flat_bank.matgrad(wi,pre.T,x2)
        del x2
        dx = torch.mm(pre, wi, out_dtype=torch.float32)
        del pre
        _grad(n2.weight,normcp.backward(ck2,n2.weight,dx,g,n2.eps))
        del ck2,dx,hb
        if tape is None:tape=replay()
        dx=branch.backward(mod,tape,g,TrieAttention,_grad)
        if idx is not None:g=torch.zeros_like(dx).index_copy_(0,idx,g)
        _grad(n1.weight,normcp.backward(ck1,n1.weight,dx,g,n1.eps))
        if CUR.spill is not None and mod.layer_idx<CUR.spill.count:CUR.spill.release(mod.layer_idx)
        return g

    class Layer(torch.autograd.Function):
        """A decoder layer with an explicitly managed recomputation tape."""

        @staticmethod
        def forward(ctx, h, mod, pe):
            ctx.args = (mod, pe, CUR.sb)
            flat_bank.bind(mod,False)
            try:out,ctx.hb=layer_pass(mod,h,pe,CUR.sb,True)
            finally:flat_bank.release(mod)
            return out

        @staticmethod
        def backward(ctx, g):
            mod, pe, sb = ctx.args
            hb, ctx.hb = ctx.hb, None
            flat_bank.bind(mod,True)
            try:return layer_backward(mod,hb,pe,sb,g.contiguous()),None,None
            finally:flat_bank.release(mod)

    def layer_forward(self, h, position_embeddings=None, attention_mask=None, **kwargs):
        if torch.is_grad_enabled() and h.requires_grad:
            return Layer.apply(h, self, position_embeddings)
        flat_bank.bind(self,False)
        try:return layer_pass(self,h,position_embeddings,CUR.sb,False)[0]
        finally:flat_bank.release(self)
    return layer_forward


def install(M, text_model):
    """Route the decoder layers of the HF Qwen3.5 text model through the trie versions of the token mixers and the
    fused kernels."""
    for i, layer in enumerate(text_model.layers):
        layer.layer_idx = i
        layer.final = i==len(text_model.layers)-1 and layer.layer_type!="linear_attention"
        lins = [layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj]
        lins += [layer.linear_attn.out_proj] if layer.layer_type == "linear_attention" else [layer.self_attn.o_proj]
        assert all(lin.bias is None for lin in lins), "the fused products assume bias-free projections"
    M.Qwen3_5DecoderLayer.forward = make_layer(M)
    M.Qwen3_5RMSNorm.forward = rmsnorm_forward
