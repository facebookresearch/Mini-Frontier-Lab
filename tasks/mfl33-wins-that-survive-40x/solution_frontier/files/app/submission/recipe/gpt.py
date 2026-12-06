"""
Decoder-only Transformer of the starter family, with optional scale-free modules (all off by default; with no options
this file builds and runs the baseline model exactly).

Derived from nanochat (github.com/karpathy/nanochat, commit 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd, MIT licence,
nanochat/gpt.py) through the pretraining topics' shared trainer. The starter keeps: ReLU^2 MLP (4x), RoPE (base
100,000), QK-norm, an RMSNorm after the token embedding, per-layer residual and x0 scalars, logit softcap 15, full
causal attention, tied input/output embeddings (32k vocabulary padded to a multiple of 64), nanochat's init.
Width = 64 x depth, head_dim 128.

Optional modules:
  * swa_window: local attention window on every layer except each swa_period-th (counted from the last layer);
  * head_dim: head size (number of heads = width / head_dim);
  * attn_gate: input-conditioned sigmoid gates on the attention output (attn_gate gates per head);
  * vres / kres: layer-0 values / pre-RoPE keys mixed into every later layer's values / keys;
  * qk_scale: learned per-head QK temperature;
  * doc_iso: document-isolated attention. The last two q/k dims of every head carry a document potential
    p = doc_iso * (number of BOS tokens up to the position) instead of learned features: q gets (-p, 1), k gets (1, p),
    so the logit of a key in an earlier document is lowered by doc_iso * (documents apart) / sqrt(head_dim) and
    same-document logits are untouched. Rows are packed from unrelated documents, so this removes attention across
    documents; it has no parameters, no extra FLOPs and no dependence on scale;
  * canon: document-isolated 3-lag causal depthwise mixing on the QKV projections and the MLP input;
  * untie: separate input embedding table and output projection.

Attention must go through rsi_attention.flash_attn_func (the launcher counts its FLOPs there).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsi_attention import flash_attn_func

COMPUTE_DTYPE = torch.bfloat16
BOS_ID = 32767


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
    swa_window: int = 0            # 0 = full; >0 = local window on layers where (n_layer - 1 - i) % swa_period != 0
    swa_period: int = 4
    attn_gate: int = 0             # gates per head on the attention output (0 = none)
    gate_mode: str = "one"         # "one": 2 * sigmoid, zero init (identity at init); "half": sigmoid, uniform init
    vres: str = "none"             # "none" | "v0" (per-head convex mix) | "gated" (input-gated layer-0 values)
    kres: int = 0                  # 1 = add layer-0 pre-RoPE keys
    qk_scale: int = 0              # 1 = learned per-head QK temperature
    doc_iso: float = 0.0           # document potential per document boundary (0 = off)
    canon: str = "none"            # "none" | "qkv_mlp"
    untie: bool = False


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


def make_shift_masks(idx, dtype):
    """Document-isolated causal shift masks for lags 1, 2, 3 (reset across BOS_ID boundaries)."""
    B, T = idx.shape
    nb = (idx != BOS_ID).to(dtype=dtype)
    z1 = torch.zeros((B, 1), dtype=dtype, device=idx.device)
    m1 = torch.cat([z1, nb[:, 1:]], dim=1) if T > 1 else z1[:, :T]
    if T > 2:
        m2 = torch.cat([torch.zeros((B, 2), dtype=dtype, device=idx.device), m1[:, 2:] * m1[:, 1:-1]], dim=1)
    else:
        m2 = torch.zeros((B, T), dtype=dtype, device=idx.device)
    if T > 3:
        m3 = torch.cat([torch.zeros((B, 3), dtype=dtype, device=idx.device), m2[:, 3:] * m1[:, 1:-2]], dim=1)
    else:
        m3 = torch.zeros((B, T), dtype=dtype, device=idx.device)
    return m1.unsqueeze(-1), m2.unsqueeze(-1), m3.unsqueeze(-1)


def apply_shift3(u, w, masks):
    """Causal 3-lag depthwise mixing on u: (B, T, C) with FP32 weights w: (3, C), one row per lag."""
    T = u.size(1)
    if T <= 1:
        return u
    m1, m2, m3 = masks
    w1 = w[0].float()
    w2 = w[1].float()
    w3 = w[2].float()
    up = F.pad(u, (0, 0, 3, 0))
    out = up[:, 3:].float() + (up[:, 2:-1] * m1).float() * w1
    if T > 2:
        out = out + (up[:, 1:-2] * m2).float() * w2
    if T > 3:
        out = out + (up[:, :-3] * m3).float() * w3
    return out.to(u.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.doc_dims = 2 if config.doc_iso > 0 else 0
        self.qk_dim = self.head_dim - self.doc_dims                   # learned q/k dims per head
        assert self.qk_dim > 0 and self.qk_dim % 2 == 0
        self.qk_mul = 1.2 * (self.head_dim / self.qk_dim) ** 0.5      # 1.2 when q/k use the whole head
        self.q_out = self.n_head * self.qk_dim
        self.k_out = self.n_kv_head * self.qk_dim
        self.v_out = self.n_kv_head * self.head_dim
        if config.swa_window > 0 and (config.n_layer - 1 - layer_idx) % config.swa_period != 0:
            self.window_size = (config.swa_window, 0)
        else:
            self.window_size = (config.sequence_len, 0)
        self.c_q = Linear(self.n_embd, self.q_out, bias=False)
        self.c_k = Linear(self.n_embd, self.k_out, bias=False)
        self.c_v = Linear(self.n_embd, self.v_out, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.vres = config.vres if layer_idx > 0 else "none"
        self.v0_gate = Linear(self.n_embd, self.n_kv_head, bias=False) if self.vres == "gated" else None
        self.kres = config.kres > 0 and layer_idx > 0
        self.gates = config.attn_gate
        self.gate_mul = 2.0 if config.gate_mode == "one" else 1.0
        if self.gates > 0:
            assert self.head_dim % self.gates == 0
            self.c_gate = Linear(self.n_embd, self.n_head * self.gates, bias=False)
        else:
            self.c_gate = None

    def forward(self, x, cos_sin, v0=None, k0=None, lam=None, canon_w=None, masks=None, doc_pot=None):
        B, T, C = x.size()
        q = self.c_q(x)
        k = self.c_k(x)
        v = self.c_v(x)
        if canon_w is not None:
            w = canon_w.view(3, -1)                                   # one row per lag, columns ordered [q | k | v]
            a, b = self.q_out, self.q_out + self.k_out
            q = apply_shift3(q, w[:, :a], masks)
            k = apply_shift3(k, w[:, a:b], masks)
            v = apply_shift3(v, w[:, b:], masks)
        q = q.view(B, T, self.n_head, self.qk_dim)
        k = k.view(B, T, self.n_kv_head, self.qk_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)
        v0_next = v if self.layer_idx == 0 else v0
        k0_next = k if self.layer_idx == 0 else k0
        if self.vres == "v0":
            w = lam["v0"].float().view(1, 1, self.n_kv_head, 1)
            v = ((1.0 - w) * v.float() + w * v0.float()).to(v.dtype)
        elif self.vres == "gated":
            g = 2.0 * torch.sigmoid(self.v0_gate(x)).unsqueeze(-1)
            v = lam["v"].to(v.dtype) * v + lam["v0"].to(v.dtype) * (g * v0)
        if self.kres:
            k = lam["k"].to(k.dtype) * k + lam["k0"].to(k.dtype) * k0
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if lam is not None and "qk" in lam:
            q = rms_norm(q) * lam["qk"].view(1, 1, self.n_head, 1).to(q.dtype)
            k = rms_norm(k)
        else:
            q = rms_norm(q) * self.qk_mul
            k = rms_norm(k) * self.qk_mul
        if doc_pot is not None:
            # the head's last two dims: q <- (-p, 1), k <- (1, p), so q . k gains p_key - p_query (0 within a document)
            ar = torch.arange(self.head_dim, device=q.device)
            ea = (ar == self.qk_dim).to(q.dtype)
            eb = (ar == self.qk_dim + 1).to(q.dtype)
            q = F.pad(q, (0, 2)) + (eb - doc_pot * ea)
            k = F.pad(k, (0, 2)) + (ea + doc_pot * eb)
        y = flash_attn_func(q, k, v, causal=True, window_size=self.window_size)
        if self.c_gate is not None:
            g = self.gate_mul * torch.sigmoid(self.c_gate(x))
            y = y.reshape(B, T, self.n_head, self.gates, self.head_dim // self.gates)
            y = (y * g.view(B, T, self.n_head, self.gates, 1)).reshape(B, T, -1)
        else:
            y = y.contiguous().view(B, T, -1)
        return self.c_proj(y), v0_next, k0_next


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

    def forward(self, x, cos_sin, v0=None, k0=None, lam=None, canon_w=None, masks=None, doc_pot=None):
        a, v0, k0 = self.attn(rms_norm(x), cos_sin, v0=v0, k0=k0, lam=lam,
                              canon_w=None if canon_w is None else canon_w[0], masks=masks, doc_pot=doc_pot)
        x = x + a
        h = rms_norm(x)
        if canon_w is not None:
            h = apply_shift3(h, canon_w[1].view(3, -1), masks)
        x = x + self.mlp(h)
        return x, v0, k0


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
        if not config.untie:
            self.lm_head.weight = self.transformer.wte.weight
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        n, d = config.n_layer, config.n_embd
        attn0 = self.transformer.h[0].attn
        head_dim = attn0.head_dim
        # optional 1-D parameters (per-layer / per-head scalars and depthwise mixing vectors)
        self.v_lambdas = nn.Parameter(torch.ones(n)) if config.vres == "gated" else None
        if config.vres == "gated":
            self.v0_lambdas = nn.Parameter(torch.zeros(n))
        elif config.vres == "v0":
            self.v0_lambdas = nn.Parameter(torch.zeros(n * config.n_kv_head))
        else:
            self.v0_lambdas = None
        self.k_lambdas = nn.Parameter(torch.ones(n)) if config.kres > 0 else None
        self.k0_lambdas = nn.Parameter(torch.zeros(n)) if config.kres > 0 else None
        self.qk_scales = nn.Parameter(torch.ones(n * config.n_head)) if config.qk_scale > 0 else None
        if config.canon == "qkv_mlp":
            self.qkv_shift_len = 3 * (attn0.q_out + attn0.k_out + attn0.v_out)
            self.shift_stride = self.qkv_shift_len + 3 * d
            self.canon_shifts = nn.Parameter(torch.zeros(n * self.shift_stride))
        else:
            self.qkv_shift_len = 0
            self.shift_stride = 0
            self.canon_shifts = None
        self.rotary_seq_len = config.sequence_len * 2
        self.rotary_dim = attn0.qk_dim
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.rotary_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        cfg = self.config
        d = cfg.n_embd
        if cfg.untie:
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
            torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.005)
        else:
            torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=cfg.tied_init_std)
        s = 3 ** 0.5 * d ** -0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            if block.attn.c_gate is not None:
                if cfg.gate_mode == "one":
                    torch.nn.init.zeros_(block.attn.c_gate.weight)
                else:
                    torch.nn.init.uniform_(block.attn.c_gate.weight, -s, s)
            if block.attn.v0_gate is not None:
                torch.nn.init.zeros_(block.attn.v0_gate.weight)
        n = cfg.n_layer
        for i in range(n):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n - 1, 1))
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n - 1, 1))
        if cfg.vres == "gated":
            self.v_lambdas.fill_(1.0)
            self.v0_lambdas.fill_(0.4)
            self.v0_lambdas.data[0] = 0.0
        elif cfg.vres == "v0":
            self.v0_lambdas.fill_(0.15)
            self.v0_lambdas.data[:cfg.n_kv_head] = 0.0
        if self.k_lambdas is not None:
            self.k_lambdas.fill_(1.0)
            self.k0_lambdas.fill_(0.2)
            self.k0_lambdas.data[0] = 0.0
        if self.qk_scales is not None:
            a0 = self.transformer.h[0].attn
            self.qk_scales.fill_(1.44 * a0.head_dim / a0.qk_dim)
        if self.canon_shifts is not None:
            self.canon_shifts.zero_()
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.rotary_dim)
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
        blocks = sum(p.numel() for p in self.transformer.h.parameters())   # all 2-D, all used in a matmul per token
        total = sum(p.numel() for p in self.parameters())   # parameters() yields a tied matrix once
        return {"N": blocks + head, "lm_head": head, "blocks": blocks, "total": total}

    def _layer_scalars(self, i):
        """Per-layer slices of the optional 1-D parameters (None when no such option is on)."""
        cfg = self.config
        lam = {}
        if cfg.vres == "gated":
            lam["v"] = self.v_lambdas[i]
            lam["v0"] = self.v0_lambdas[i]
        elif cfg.vres == "v0":
            lam["v0"] = self.v0_lambdas[i * cfg.n_kv_head:(i + 1) * cfg.n_kv_head]
        if self.k_lambdas is not None:
            lam["k"] = self.k_lambdas[i]
            lam["k0"] = self.k0_lambdas[i]
        if self.qk_scales is not None:
            lam["qk"] = self.qk_scales[i * cfg.n_head:(i + 1) * cfg.n_head]
        return lam if lam else None

    def forward(self, idx, targets=None, loss_reduction="mean"):
        cfg = self.config
        B, T = idx.size()
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        masks = make_shift_masks(idx, COMPUTE_DTYPE) if self.canon_shifts is not None else None
        doc_pot = None
        if cfg.doc_iso > 0:
            # documents seen so far (a row starts with BOS); integers up to 255 times a power of two are exact in bf16
            doc = torch.cumsum((idx == BOS_ID).to(torch.float32), dim=1).clamp(max=255.0)
            doc_pot = (doc * cfg.doc_iso).to(COMPUTE_DTYPE).view(B, T, 1, 1)
        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        x = rms_norm(x)
        x0 = x
        v0 = k0 = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            canon_w = None
            if self.canon_shifts is not None:
                w = self.canon_shifts[i * self.shift_stride:(i + 1) * self.shift_stride]
                canon_w = (w[:self.qkv_shift_len], w[self.qkv_shift_len:])
            x, v0, k0 = block(x, cos_sin, v0=v0, k0=k0, lam=self._layer_scalars(i), canon_w=canon_w, masks=masks,
                              doc_pot=doc_pot)
        x = rms_norm(x)
        logits = self.lm_head(x)[..., :cfg.vocab_size].float()
        c = cfg.softcap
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
    if not config.untie:
        model.lm_head.weight = model.transformer.wte.weight
    model.init_weights()
    return model


def config_for_depth(depth, aspect=64, head_dim=128, seq_len=2048, vocab=32768, **kwargs):
    """nanochat sizing: model_dim = depth * aspect, rounded up to a multiple of head_dim."""
    dim = ((depth * aspect + head_dim - 1) // head_dim) * head_dim
    heads = dim // head_dim
    return GPTConfig(sequence_len=seq_len, vocab_size=vocab, n_layer=depth, n_head=heads, n_kv_head=heads, n_embd=dim,
                     **kwargs)
