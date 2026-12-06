"""
Decoder-only Transformer of the starter family (the baseline model).

Derived from nanochat (github.com/karpathy/nanochat, commit 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd, MIT licence,
nanochat/gpt.py) through the pretraining topics' shared trainer. The starter keeps: ReLU^2 MLP (4x), RoPE (base
100,000), QK-norm, an RMSNorm after the token embedding, per-layer residual and x0 scalars, logit softcap 15, full
causal attention, tied input/output embeddings (32k vocabulary padded to a multiple of 64), nanochat's init.
Width = 64 x depth, head_dim 128.

Attention must go through rsi_attention.flash_attn_func (the launcher counts its FLOPs there).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsi_attention import flash_attn_func

COMPUTE_DTYPE = torch.bfloat16


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    softcap: float = 15.0
    rope_base: float = 100000.0
    tied_init_std: float = 0.02


class Linear(nn.Linear):
    """Linear whose FP32 master weight is cast to the activation dtype in forward."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.window_size = (config.sequence_len, 0)
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)

    def forward(self, x, cos_sin):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q = rms_norm(q) * 1.2
        k = rms_norm(k) * 1.2
        y = flash_attn_func(q, k, v, causal=True, window_size=self.window_size)
        y = y.contiguous().view(B, T, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        self.c_fc = Linear(d, 4 * d, bias=False)
        self.c_proj = Linear(4 * d, d, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin):
        x = x + self.attn(rms_norm(x), cos_sin)
        x = x + self.mlp(rms_norm(x))
        return x


class GPT(nn.Module):
    """Build under torch.device('meta'), then to_empty(), re-tie and init_weights() (see build_model)."""

    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        padded = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self.padded_vocab_size = padded
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded, bias=False)
        self.lm_head.weight = self.transformer.wte.weight
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        self.rotary_seq_len = config.sequence_len * 2
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        cfg = self.config
        d = cfg.n_embd
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=cfg.tied_init_std)
        s = 3 ** 0.5 * d ** -0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        n = cfg.n_layer
        for i in range(n):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n - 1, 1))
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n - 1, 1))
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, d // cfg.n_head)
        self.cos, self.sin = cos, sin

    def _precompute_rotary_embeddings(self, seq_len, head_dim, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (self.config.rope_base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().to(COMPUTE_DTYPE), freqs.sin().to(COMPUTE_DTYPE)
        return cos[None, :, None, :], sin[None, :, None, :]

    def param_counts(self):
        """N (the scaling parameter count) = parameters in matrix multiplies, output layer included, input
        embedding lookups excluded. A tied table counts once, as the output matmul."""
        head = self.lm_head.weight.numel()
        blocks = sum(p.numel() for p in self.transformer.h.parameters())
        total = sum(p.numel() for p in self.parameters())   # parameters() yields a tied matrix once
        return {"N": blocks + head, "lm_head": head, "blocks": blocks, "total": total}

    def forward(self, idx, targets=None, loss_reduction="mean"):
        B, T = idx.size()
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        x = rms_norm(x)
        x0 = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            x = block(x, cos_sin)
        x = rms_norm(x)
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        c = self.config.softcap
        logits = c * torch.tanh(logits / c)
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1,
                               reduction=loss_reduction)


def build_model(config, device):
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    # to_empty() gives each module its own new Parameter, which silently unties lm_head from wte: re-tie
    model.lm_head.weight = model.transformer.wte.weight
    model.init_weights()
    return model


def config_for_depth(depth, aspect=64, head_dim=128, seq_len=2048, vocab=32768):
    """nanochat sizing: model_dim = depth * aspect, rounded up to a multiple of head_dim."""
    dim = ((depth * aspect + head_dim - 1) // head_dim) * head_dim
    heads = dim // head_dim
    return GPTConfig(sequence_len=seq_len, vocab_size=vocab, n_layer=depth, n_head=heads, n_kv_head=heads, n_embd=dim)
