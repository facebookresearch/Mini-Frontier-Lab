"""
Decoder-only Transformer with switches for each architecture arm.

Adds, to the nanochat fork below, tied input/output embeddings (`tie_embeddings`, init std `tied_init_std`), an explicit width independent of
depth, and the "starter" preset (nanochat-modern without value embeddings, full attention, tied 32k vocabulary).

Forked from nanochat (github.com/karpathy/nanochat, commit 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd,
MIT licence, nanochat/gpt.py). Every nanochat feature can be turned off, which gives the
classic Llama-style baseline:

  classic: learnable RMSNorm, RoPE base 10,000, SwiGLU MLP, full causal attention,
           no QK-norm / value embeddings / smear / backout / residual scalars / softcap,
           GPT-2-style normal init.
  modern:  nanochat as of 92d63d4 (ReLU^2, QK-norm, value embeddings, smear, backout,
           x0 and residual scalars, logit softcap, sliding windows, its init).
"""

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_attention import flash_attn

COMPUTE_DTYPE = torch.bfloat16


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "L"      # L = full context, S = quarter context, tiled; last layer always L
    mlp: str = "relu2"             # relu2 | swiglu
    mlp_hidden: int = 0            # 0 = 4*d for relu2, 8/3*d rounded up to 128 for swiglu
    qk_norm: bool = True
    value_embeds: bool = True
    smear: bool = True
    backout: bool = True
    scalars: bool = True           # per-layer residual and x0 scalars
    emb_norm: bool = True          # RMSNorm right after the token embedding
    learnable_norm: bool = False   # RMSNorm with a learnable gain (Llama)
    softcap: float = 15.0          # 0 = off
    rope_base: float = 100000.0
    init: str = "nanochat"         # nanochat | classic
    tie_embeddings: bool = False   # lm_head.weight is transformer.wte.weight (stored once)
    tied_init_std: float = 0.02

    @staticmethod
    def preset(name, **kw):
        if name == "modern":
            base = dict(window_pattern="SSSL")   # nanochat base_train default
        elif name == "starter":
            # starter: nanochat-modern minus value embeddings, smear and backout (token-mixing extras), with full
            # causal attention and tied embeddings. Keeps ReLU^2, QK-norm, embedding norm, x0/residual scalars, softcap 15.
            base = dict(window_pattern="L", value_embeds=False, smear=False, backout=False, tie_embeddings=True)
        elif name == "classic":
            base = dict(window_pattern="L", mlp="swiglu", qk_norm=False, value_embeds=False, smear=False,
                        backout=False, scalars=False, emb_norm=False, learnable_norm=True, softcap=0.0,
                        rope_base=10000.0, init="classic")
        else:
            raise ValueError(name)
        base.update(kw)
        return GPTConfig(**base)


class Linear(nn.Linear):
    """Linear whose FP32 master weight is cast to the activation dtype in forward."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


class Norm(nn.Module):
    def __init__(self, dim, learnable):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim)) if learnable else None

    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        return F.rms_norm(x, (x.size(-1),), w)


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        use_ve = config.value_embeds and has_ve(layer_idx, config.n_layer)
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if use_ve else None

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.config.qk_norm:
            q = F.rms_norm(q, (q.size(-1),)) * 1.2
            k = F.rms_norm(k, (k.size(-1),)) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        y = y.contiguous().view(B, T, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.kind = config.mlp
        d = config.n_embd
        if self.kind == "relu2":
            h = config.mlp_hidden or 4 * d
            self.c_fc = Linear(d, h, bias=False)
        else:
            h = config.mlp_hidden or 128 * math.ceil(8 * d / 3 / 128)
            self.c_fc = Linear(d, 2 * h, bias=False)      # gate and up projections fused
        self.c_proj = Linear(h, d, bias=False)

    def forward(self, x):
        if self.kind == "relu2":
            x = F.relu(self.c_fc(x)).square()
        else:
            g, u = self.c_fc(x).chunk(2, dim=-1)
            x = F.silu(g) * u
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.norm1 = Norm(config.n_embd, config.learnable_norm)
        self.norm2 = Norm(config.n_embd, config.learnable_norm)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(self.norm1(x), ve, cos_sin, window_size)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    """Build under torch.device('meta'), then to_empty() and init_weights()."""

    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        padded = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        self.padded_vocab_size = padded
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.norm_f = Norm(config.n_embd, config.learnable_norm)
        self.emb_norm = Norm(config.n_embd, False) if config.emb_norm else None
        self.lm_head = Linear(config.n_embd, padded, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight
        if config.scalars:
            self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
            self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        if config.smear:
            self.smear_gate = Linear(24, 1, bias=False)
            self.smear_lambda = nn.Parameter(torch.zeros(1))
        if config.backout:
            self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded, kv_dim) for i in range(config.n_layer)
                                           if config.value_embeds and has_ve(i, config.n_layer)})
        self.rotary_seq_len = config.sequence_len * 2
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        cfg = self.config
        d = cfg.n_embd
        if cfg.init == "nanochat":
            if cfg.tie_embeddings:
                torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=cfg.tied_init_std)
            else:
                torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
                torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
            s = 3 ** 0.5 * d ** -0.5
            for block in self.transformer.h:
                torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
                torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
                torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
                torch.nn.init.zeros_(block.attn.c_proj.weight)
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
                torch.nn.init.zeros_(block.mlp.c_proj.weight)
            for ve in self.value_embeds.values():
                torch.nn.init.uniform_(ve.weight, -s, s)
            for block in self.transformer.h:
                if block.attn.ve_gate is not None:
                    torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        else:  # classic GPT-2 / Llama style
            std = 0.02
            proj_std = 0.02 / math.sqrt(2 * cfg.n_layer)
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=std)
            if not cfg.tie_embeddings:
                torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)
            for block in self.transformer.h:
                for lin in (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.mlp.c_fc):
                    torch.nn.init.normal_(lin.weight, mean=0.0, std=std)
                torch.nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=proj_std)
                torch.nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=proj_std)
        for m in self.modules():
            if isinstance(m, Norm) and m.weight is not None:
                torch.nn.init.ones_(m.weight)
        n = cfg.n_layer
        if cfg.scalars:
            for i in range(n):
                self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n - 1, 1))
                self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n - 1, 1))
        if cfg.smear:
            torch.nn.init.zeros_(self.smear_lambda)
            torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        if cfg.backout:
            torch.nn.init.constant_(self.backout_lambda, 0.2)
        head_dim = d // cfg.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        if cfg.init == "nanochat":
            # nanochat keeps the embedding tables in bf16 (Adam tolerates it, saves memory); a tied table stays FP32
            if not cfg.tie_embeddings:
                self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (self.config.rope_base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().to(COMPUTE_DTYPE), freqs.sin().to(COMPUTE_DTYPE)
        return cos[None, :, None, :], sin[None, :, None, :]

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128
        sizes = [(long_window, 0) if pattern[i % len(pattern)] == "L" else (short_window, 0)
                 for i in range(config.n_layer)]
        sizes[-1] = (long_window, 0)
        return sizes

    # ---------- accounting ----------
    def num_matmul_params(self):
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))

    def estimate_flops(self):
        """Training FLOPs per token: 6 x matmul params + attention (PaLM convention), windows counted."""
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        attn = sum(12 * h * q * min(w[0] if w[0] >= 0 else t, t) for w in self.window_sizes)
        return 6 * self.num_matmul_params() + attn

    def param_counts(self):
        wte = self.transformer.wte.weight.numel()
        ve = sum(p.numel() for p in self.value_embeds.parameters())
        head = self.lm_head.weight.numel()
        blocks = sum(p.numel() for p in self.transformer.h.parameters())
        total = sum(p.numel() for p in self.parameters())   # parameters() yields a tied matrix once
        return {"wte": wte, "value_embeds": ve, "lm_head": head, "blocks": blocks, "tied": self.config.tie_embeddings,
                "scaling_params": blocks + head, "total": total}

    # ---------- forward ----------
    def forward(self, idx, targets=None, loss_reduction="mean"):
        B, T = idx.size()
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        if self.emb_norm is not None:
            x = self.emb_norm(x)
        if self.config.smear:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        x0 = x
        n = self.config.n_layer
        backout_layer = n // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            if self.config.scalars:
                x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
            if self.config.backout and i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = self.norm_f(x)
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        if self.config.softcap > 0:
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
    if config.tie_embeddings:
        # to_empty() gives each module its own new Parameter, which silently unties lm_head from wte: re-tie
        model.lm_head.weight = model.transformer.wte.weight
    model.init_weights()
    return model


def config_for_depth(preset, depth, aspect=64, head_dim=128, seq_len=2048, vocab=50257, width=0, **kw):
    """nanochat sizing: model_dim = depth * aspect, rounded up to a multiple of head_dim; width > 0 sets it directly."""
    dim = width if width > 0 else ((depth * aspect + head_dim - 1) // head_dim) * head_dim
    assert dim % head_dim == 0, (dim, head_dim)
    heads = dim // head_dim
    return GPTConfig.preset(preset, sequence_len=seq_len, vocab_size=vocab, n_layer=depth, n_head=heads,
                            n_kv_head=heads, n_embd=dim, **kw)
