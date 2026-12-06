"""Packed BF16 Qwen3-MoE actor with frozen experts and trainable shared attention."""
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from flash_attn import flash_attn_varlen_func
from flash_attn.layers.rotary import apply_rotary_emb
from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
from flash_attn.ops.triton.layer_norm import rms_norm_fn
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint


@triton.jit
def _swiglu(z, out, n: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, block)
    a = tl.load(z + row * (2*n) + c, c < n, other=0).to(tl.float32)
    b = tl.load(z + row * (2*n) + n + c, c < n, other=0).to(tl.float32)
    tl.store(out + row*n + c, a * tl.sigmoid(a) * b, c < n)


@triton.jit
def _swiglu_grad(z, grad, dz, n: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, block)
    a = tl.load(z + row * (2*n) + c, c < n, other=0).to(tl.float32)
    b = tl.load(z + row * (2*n) + n + c, c < n, other=0).to(tl.float32)
    g = tl.load(grad + row*n + c, c < n, other=0).to(tl.float32)
    s = tl.sigmoid(a)
    tl.store(dz + row * (2*n) + c, g*b*s*(1+a*(1-s)), c < n)
    tl.store(dz + row * (2*n) + n + c, g*a*s, c < n)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        r, width = z.shape
        n = width//2
        y = z.new_empty(r, n)
        _swiglu[(r,)](z, y, n, triton.next_power_of_2(n))
        ctx.save_for_backward(z)
        return y

    @staticmethod
    def backward(ctx, grad):
        (z,) = ctx.saved_tensors
        r, width = z.shape
        n = width//2
        dz = torch.empty_like(z)
        _swiglu_grad[(r,)](z, grad.contiguous(), dz, n, triton.next_power_of_2(n))
        return dz


def param(*shape, train=False):
    return nn.Parameter(torch.empty(shape, device="cuda", dtype=torch.bfloat16), requires_grad=train)


def rms(x, w):
    return rms_norm_fn(x, w, None, eps=1e-6)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = param(5120, 2048, train=True)
        self.proj = param(2048, 4096, train=True)
        self.qnorm = param(128, train=True)
        self.knorm = param(128, train=True)
        self.inorm = param(2048, train=True)
        self.postnorm = param(2048, train=True)
        self.router = param(128, 2048)
        self.gate_up = param(128, 1536, 2048)
        self.down = param(128, 2048, 768)
        self.register_buffer("exclusive_experts", torch.arange(1,129,device="cuda",dtype=torch.int32))

    def dense_hf(self):
        return {"self_attn.q_proj.weight":self.qkv[:4096], "self_attn.k_proj.weight":self.qkv[4096:4608],
                "self_attn.v_proj.weight":self.qkv[4608:], "self_attn.o_proj.weight":self.proj,
                "self_attn.q_norm.weight":self.qnorm, "self_attn.k_norm.weight":self.knorm,
                "input_layernorm.weight":self.inorm, "post_attention_layernorm.weight":self.postnorm}

    def moe(self, x):
        score, experts = F.linear(x, self.router).topk(8, dim=-1)
        prob = F.softmax(score.float(), dim=-1).to(x.dtype)
        ids, order = torch.sort(experts.flatten().int(), stable=True)
        ends = torch.searchsorted(ids, self.exclusive_experts, out_int32=True)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        routed = x.index_select(0, order // 8)
        z = torch._grouped_mm(routed, self.gate_up.transpose(1,2), offs=ends)
        y = torch._grouped_mm(SwiGLU.apply(z), self.down.transpose(1,2), offs=ends)
        y = y.index_select(0, inv).view(-1,8,2048)
        return torch.bmm(prob.unsqueeze(1), y).squeeze(1)

    def forward(self, x, cu, longest, cos, sin):
        q, k, v = F.linear(rms(x,self.inorm), self.qkv).split([4096,512,512], dim=-1)
        q = rms(q.reshape(-1,32,128), self.qnorm)
        k = rms(k.reshape(-1,4,128), self.knorm)
        q = apply_rotary_emb(q,cos,sin,cu_seqlens=cu,max_seqlen=longest)
        k = apply_rotary_emb(k,cos,sin,cu_seqlens=cu,max_seqlen=longest)
        att = flash_attn_varlen_func(q, k, v.reshape(-1,4,128).contiguous(), cu, cu, longest, longest, causal=True)
        h = x + F.linear(att.reshape(-1,4096), self.proj)
        return h + self.moe(rms(h, self.postnorm))


class Policy(nn.Module):
    def __init__(self, base, layers=48):
        super().__init__()
        self.emb = param(151936,2048)
        self.head = param(151936,2048)
        self.norm = param(2048, train=True)
        self.blocks = nn.ModuleList(Block() for _ in range(layers))
        freq = 1.0 / (1_000_000.0 ** (torch.arange(0,128,2,device="cuda",dtype=torch.float32)/128))
        angles = torch.outer(torch.arange(12288,device="cuda",dtype=torch.float32),freq)
        self.register_buffer("cos", angles.cos().bfloat16())
        self.register_buffer("sin", angles.sin().bfloat16())
        self.load_base(Path(base))

    def dense_hf(self):
        for i, block in enumerate(self.blocks):
            for name, tensor in block.dense_hf().items():
                yield f"model.layers.{i}.{name}", tensor
        yield "model.norm.weight", self.norm

    @torch.no_grad()
    def load_base(self, base):
        index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
        with ExitStack() as stack:
            handles = {s:stack.enter_context(safe_open(base/s, framework="pt", device="cpu")) for s in set(index.values())}
            def copy(name, dst):
                src = handles[index[name]].get_tensor(name)
                assert src.shape == dst.shape and src.dtype == dst.dtype
                dst.copy_(src, non_blocking=True)
            for name, dst in self.dense_hf():
                copy(name,dst)
            copy("model.embed_tokens.weight",self.emb)
            copy("lm_head.weight",self.head)
            for i,b in enumerate(self.blocks):
                prefix = f"model.layers.{i}.mlp."
                copy(prefix+"gate.weight",b.router)
                for e in range(128):
                    p = prefix+f"experts.{e}."
                    copy(p+"gate_proj.weight", b.gate_up[e,:768])
                    copy(p+"up_proj.weight", b.gate_up[e,768:])
                    copy(p+"down_proj.weight", b.down[e])
            torch.cuda.synchronize()

    @torch.no_grad()
    def save_dense(self, path):
        temp = path.with_suffix(".part")
        save_file({name: t.detach().cpu().contiguous() for name,t in self.dense_hf()}, str(temp))
        temp.replace(path)

    def hidden(self, tokens, cu, longest, grad=True, policy_temperature=1.0):
        h = F.embedding(tokens, self.emb)
        if grad:
            h.requires_grad_(True)
        for layer in self.blocks:
            if grad:
                h = checkpoint(layer,h,cu,longest,self.cos,self.sin,use_reentrant=True,preserve_rng_state=False)
            else:
                h = layer(h,cu,longest,self.cos,self.sin)
        norm=self.norm
        if policy_temperature!=1.0:
            norm=(norm.float()/policy_temperature).to(norm.dtype)
        return rms(h,norm)

    def logprobs(self, tokens, labels, cu, longest, grad=True, return_entropy=False, policy_temperature=1.0):
        normalized = self.hidden(tokens,cu,longest,grad,policy_temperature)
        logits = F.linear(normalized,self.head)
        if return_entropy:
            from entropy import TokenStatistics
            return TokenStatistics.apply(logits,labels)
        losses, _ = cross_entropy_loss(logits, labels, inplace_backward=True)
        return -losses


class ShardedAdam:
    """Replicated BF16 actor parameters with a reduce-scattered FP32 Adam master."""
    def __init__(self, model, rank, world):
        self.rank, self.world = rank, world
        params = [p for p in model.parameters() if p.requires_grad]
        total = sum(p.numel() for p in params)
        self.chunk = math.ceil(total/world)
        device = params[0].device
        self.weights = torch.zeros(self.chunk*world, device=device, dtype=torch.bfloat16)
        off = 0
        with torch.no_grad():
            for p in params:
                flat = self.weights[off:off+p.numel()].view_as(p)
                flat.copy_(p)
                p.data = flat
                off += p.numel()
        self.grads = torch.zeros_like(self.weights)
        off = 0
        for p in params:
            p.grad = self.grads[off:off+p.numel()].view_as(p)
            off += p.numel()
        self.local = self.weights.narrow(0, rank*self.chunk, self.chunk)
        self.master = nn.Parameter(self.local.float())
        self.opt = torch.optim.AdamW([self.master], lr=1e-5, betas=(0.9,0.95), eps=1e-8, weight_decay=0, fused=True)

    @torch.no_grad()
    def step(self, lr, clip=1.0):
        local_grad = torch.empty_like(self.local)
        if self.world > 1:
            dist.reduce_scatter_tensor(local_grad, self.grads)
        else:
            local_grad.copy_(self.grads)
        g = local_grad.float()
        norm_sq = torch.dot(g,g)
        if self.world > 1:
            dist.all_reduce(norm_sq)
        norm = norm_sq.sqrt()
        val = norm.item()
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite gradient norm {val}")
        g.mul_((clip / (norm + 1e-8)).clamp(max=1))
        self.master.grad = g
        self.opt.param_groups[0]["lr"] = lr
        self.opt.step()
        self.master.grad = None
        update = self.master.bfloat16()
        if self.world > 1:
            dist.all_gather_into_tensor(self.weights, update)
        else:
            self.local.copy_(update)
        self.grads.zero_()
        return val

    def reset_moments(self):
        self.opt.state.clear()
