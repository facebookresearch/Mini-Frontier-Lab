"""Submission interface (self-contained): load(ckpt_dir, device) -> model; model(idx) -> logits (B, T, 50257)
for idx (B, T) int64. The starter's decoder.
Built from flash_attention.py + gpt.py + a loader for config.json and weights_0..3.pt."""

import json as _json

from pathlib import Path as _Path

# ---------------- flash_attention.py ----------------

"""
Flash Attention 3 (Hopper) with a PyTorch SDPA fallback, training/eval only (no KV cache).
Adapted from nanochat 92d63d4 nanochat/flash_attention.py. The FA3 kernel comes from the
Hugging Face kernel hub at a pinned revision; that revision's torch2.10/cu128 build is imported
from $FA3_LOCAL_DIR.
"""
import os
import torch
import torch.nn.functional as F
from types import SimpleNamespace

FA3_REPO = "varunneal/flash-attention-3"
FA3_REVISION = "de87b9b5af06dd9984df595bef90b2eba44b181a"


def _load_fa3():
    if not torch.cuda.is_available() or os.environ.get("DISABLE_FA3"):
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        local = os.environ.get("FA3_LOCAL_DIR", "/opt/fa3/build/torch210-cxx11-cu128-x86_64-linux")
        if os.path.isdir(local):
            import sys
            sys.path.insert(0, local)
            from flash_attention_3 import flash_attn_interface
            return flash_attn_interface
        from kernels import get_kernel
        # pinned revision; kernels>=0.16 asks for explicit trust
        try:
            return get_kernel(FA3_REPO, revision=FA3_REVISION, trust_remote_code=True).flash_attn_interface
        except TypeError:
            return get_kernel(FA3_REPO, revision=FA3_REVISION).flash_attn_interface
    except Exception as e:  # report and fall back
        print(f"FA3 unavailable ({type(e).__name__}: {e}); using SDPA")
        return None


_fa3 = _load_fa3()
USE_FA3 = _fa3 is not None


def _sdpa(q, k, v, window):
    T = q.size(2)
    if window < 0 or window >= T:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.size(1) != k.size(1))
    i = torch.arange(T, device=q.device)
    mask = (i[None, :] <= i[:, None]) & ((i[:, None] - i[None, :]) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1))


def flash_attn_func(q, k, v, causal=True, window_size=(-1, 0)):
    """q, k, v: (B, T, H, D). Causal only."""
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    y = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), window_size[0])
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)

# ---------------- gpt.py ----------------

"""
Decoder-only Transformer (Llama-style): pre-norm RMSNorm with a learnable gain, rotary position embeddings
(base 10,000), SwiGLU MLP, untied input embedding and output head, full causal attention through
FlashAttention 3 (SDPA fallback), no biases, GPT-2-style normal init. Weights are FP32 masters cast to the
activation dtype (bf16) inside each matmul.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


COMPUTE_DTYPE = torch.bfloat16


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 50257
    n_layer: int = 20
    n_head: int = 10
    n_embd: int = 1280
    mlp_hidden: int = 0          # 0 = 8/3 * d rounded up to a multiple of 128
    rope_base: float = 10000.0


class Linear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype))


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.n_embd // cfg.n_head
        self.c_q = Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_k = Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_v = Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.c_proj = Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.window = (cfg.sequence_len, 0)

    def forward(self, x, cos, sin):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=self.window)
        return self.c_proj(y.contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.mlp_hidden or 128 * math.ceil(8 * cfg.n_embd / 3 / 128)
        self.c_fc = Linear(cfg.n_embd, 2 * h, bias=False)
        self.c_proj = Linear(h, cfg.n_embd, bias=False)

    def forward(self, x):
        g, u = self.c_fc(x).chunk(2, dim=-1)
        return self.c_proj(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(cfg.n_embd), RMSNorm(cfg.n_embd)
        self.attn, self.mlp = Attention(cfg), MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        padded = ((cfg.vocab_size + 63) // 64) * 64
        self.wte = nn.Embedding(padded, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = Linear(cfg.n_embd, padded, bias=False)
        cos, sin = self._rotary(cfg.sequence_len * 2, cfg.n_embd // cfg.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _rotary(self, seq_len, head_dim, device=None):
        inv = 1.0 / (self.config.rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        f = torch.outer(torch.arange(seq_len, dtype=torch.float32, device=device), inv)
        return f.cos().to(COMPUTE_DTYPE)[None, :, None, :], f.sin().to(COMPUTE_DTYPE)[None, :, None, :]

    @torch.no_grad()
    def init_weights(self):
        std, proj_std = 0.02, 0.02 / math.sqrt(2 * self.config.n_layer)
        nn.init.normal_(self.wte.weight, std=std)
        nn.init.normal_(self.lm_head.weight, std=std)
        for b in self.blocks:
            for lin in (b.attn.c_q, b.attn.c_k, b.attn.c_v, b.mlp.c_fc):
                nn.init.normal_(lin.weight, std=std)
            nn.init.normal_(b.attn.c_proj.weight, std=proj_std)
            nn.init.normal_(b.mlp.c_proj.weight, std=proj_std)
        for m in self.modules():
            if isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)
        self.cos, self.sin = self._rotary(self.config.sequence_len * 2, self.config.n_embd // self.config.n_head,
                                          device=self.wte.weight.device)

    def num_matmul_params(self):
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))

    def forward(self, idx, targets=None):
        B, T = idx.size()
        cos, sin = self.cos[:, :T], self.sin[:, :T]
        x = self.wte(idx).to(COMPUTE_DTYPE)
        for b in self.blocks:
            x = b(x, cos, sin)
        logits = self.lm_head(self.norm_f(x))[..., :self.config.vocab_size].float()
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def config_for_depth(depth, aspect=64, head_dim=128, seq_len=2048):
    dim = ((depth * aspect + head_dim - 1) // head_dim) * head_dim
    return GPTConfig(sequence_len=seq_len, n_layer=depth, n_head=dim // head_dim, n_embd=dim)

# ---------------- loader ----------------

def load(ckpt_dir, device="cuda"):
    ckpt_dir = _Path(ckpt_dir)
    config = _json.loads((ckpt_dir / "config.json").read_text())
    state = {}
    for i in range(4):
        state.update(torch.load(ckpt_dir / f"weights_{i}.pt", map_location="cpu"))
    with torch.device("meta"):
        model = GPT(GPTConfig(**config))
    model.to_empty(device=device)
    model.init_weights()
    model.load_state_dict(state, strict=False)
    return model.eval()
