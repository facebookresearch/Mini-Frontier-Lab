"""
Decoder-only Transformer of the starter family, with three optional scale-free architectural upgrades
(all off by default; with no options this file builds and runs the baseline model identically):
  1. Multi-head hybrid local-global attention: 64-d heads, 3:1 sliding-window attention (local/global decoupled
     50% Partial-RoPE), 4-per-head zero-init 2*sigmoid output gates, per-KV-head Layer-0 key and gated value
     residuals, and per-head-channel QK RMSNorm gains;
  2. Document-isolated sequence packing and causal depthwise mixing: parameter-free BOS-boundary potential in
     2 Q/K dims per head, BOS-reset 1-lag bigram mixing on x0, and BOS-reset 3-lag Canon mixing on QKV,
     attention output, and pre-MLP states;
  3. Channel-scaled RMSNorms (width-scaled AdamW LR) and decoupled input/output embeddings.

Attention always goes through rsi_attention.flash_attn_func.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsi_attention import flash_attn_func

COMPUTE_DTYPE = torch.bfloat16
BOS_ID = 32767


def _pad8(n):
    return ((n + 7) // 8) * 8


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
    local_rope_base: float = 0.0   # >0 = RoPE base on local sliding-window layers
    tied_init_std: float = 0.02
    swa_window: int = 0            # 0 = full; >0 = local window on layers where (n_layer - 1 - i) % swa_period != 0
    swa_period: int = 4
    attn_gate: int = 0             # 2*sigmoid zero-init gates per head on attention output (0 = none)
    vres: str = "none"             # "none" | "gated"
    kres: int = 0                  # 1 = mix layer-0 pre-RoPE keys
    kvres_head: int = 0            # 1 = per-KV-head v/v0/k/k0 lambdas
    qk_scale: int = 0              # 0 = fixed 1.2; 1 = per-head q scalar; 2 = per-head-channel q & k gains
    rope_frac: float = 1.0         # fraction of qk_dim rotated by RoPE (1.0 = full)
    doc_iso: float = 0.0           # document potential per BOS boundary in 2 q/k dims (0 = off)
    canon: str = "none"            # "none" | "qkv_mlp" | "qkv_out_mlp"
    smear: int = 0                 # 1 = document-isolated 1-lag shift on x0 after wte norm
    norm_weight: int = 0           # 1 = learnable per-channel RMSNorm weights
    untie: bool = False
    unet: int = 0                  # 1 = mirrored U-Net skips (output of layer i -> input of layer n-1-i), learned scalars
    unet_init: float = 1.0
    backout: int = 0               # 1 = subtract a learned multiple of the layer-(2n/3) residual before the final norm
    swa_mix: str = ""              # "a:b[:c...]" = local layers split heads into equal groups with these windows
    swa_grade: str = ""            # "a:b" = local-layer windows graded linearly with depth from a to b (mean (a+b)/2)
    swa_gmix: str = ""             # "a:b" = global layers split heads in half: windows a and b (b >= seq_len = full)


class Linear(nn.Linear):
    """Linear whose FP32 master weight is cast to the activation dtype in forward."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def rms_norm(x, weight=None):
    if weight is None:
        return F.rms_norm(x, (x.size(-1),))
    return F.rms_norm(x, (x.size(-1),), weight.to(dtype=x.dtype))


def apply_rotary_emb(x, cos, sin):
    rot_d = cos.size(-1) * 2
    if rot_d == x.size(-1):
        d = rot_d // 2
        x1, x2 = x[..., :d], x[..., d:]
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat([y1, y2], 3)
    d = rot_d // 2
    x1, x2, x_pass = x[..., :d], x[..., d:rot_d], x[..., rot_d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2, x_pass], 3)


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


def apply_shift1(u, w, m1):
    """Document-isolated 1-lag depthwise mixing on u: (B, T, C) with FP32 weight w: (C,)."""
    if u.size(1) <= 1:
        return u
    up = F.pad(u, (0, 0, 1, 0))
    return (up[:, 1:].float() + (up[:, :-1] * m1).float() * w.float()).to(u.dtype)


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
        self.qk_dim = self.head_dim - self.doc_dims
        assert self.qk_dim > 0 and self.qk_dim % 2 == 0
        self.qk_mul = 1.2 * (self.head_dim / self.qk_dim) ** 0.5
        self.q_out = self.n_head * self.qk_dim
        self.k_out = self.n_kv_head * self.qk_dim
        self.v_out = self.n_kv_head * self.head_dim
        self.is_local = config.swa_window > 0 and (config.n_layer - 1 - layer_idx) % config.swa_period != 0
        if self.is_local:
            self.window_size = (config.swa_window, 0)
        else:
            self.window_size = (config.sequence_len, 0)
        if self.is_local and config.swa_grade:
            wa, wb = (int(v) for v in config.swa_grade.split(":"))
            locs = [j for j in range(config.n_layer) if (config.n_layer - 1 - j) % config.swa_period != 0]
            r = locs.index(layer_idx) / max(1, len(locs) - 1)
            self.window_size = (int(round(wa + (wb - wa) * r)), 0)
        self.mix_windows = None
        mix = config.swa_mix if self.is_local else (config.swa_gmix if config.swa_window > 0 else "")
        if mix:
            ws = [min(int(v), config.sequence_len) for v in mix.split(":")]
            assert self.n_head % len(ws) == 0 and self.n_kv_head == self.n_head
            g = self.n_head // len(ws)
            spans = []                       # (first head, end head, window), equal neighbours merged
            for j, w in enumerate(ws):
                if spans and spans[-1][2] == w:
                    spans[-1] = (spans[-1][0], (j + 1) * g, w)
                else:
                    spans.append((j * g, (j + 1) * g, w))
            self.mix_windows = tuple(spans)
        self.c_q = Linear(self.n_embd, self.q_out, bias=False)
        self.c_k = Linear(self.n_embd, self.k_out, bias=False)
        self.c_v = Linear(self.n_embd, self.v_out, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.vres = config.vres if layer_idx > 0 else "none"
        self.v0_gate = Linear(self.n_embd, self.n_kv_head, bias=False) if self.vres == "gated" else None
        self.kres = config.kres > 0 and layer_idx > 0
        self.gates = config.attn_gate
        if self.gates > 0:
            assert self.head_dim % self.gates == 0
            self.c_gate = Linear(self.n_embd, self.n_head * self.gates, bias=False)
        else:
            self.c_gate = None

    def forward(self, x, cos_sin, v0=None, k0=None, lam=None, canon_qkv=None, canon_out=None, masks=None, doc_qk=None):
        B, T, _ = x.size()
        q = self.c_q(x)
        k = self.c_k(x)
        v = self.c_v(x)
        if canon_qkv is not None:
            w = canon_qkv.view(3, -1)
            a, b = self.q_out, self.q_out + self.k_out
            q = apply_shift3(q, w[:, :a], masks)
            k = apply_shift3(k, w[:, a:b], masks)
            v = apply_shift3(v, w[:, b:], masks)
        q = q.view(B, T, self.n_head, self.qk_dim)
        k = k.view(B, T, self.n_kv_head, self.qk_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)
        v0_next = v if self.layer_idx == 0 else v0
        k0_next = k if self.layer_idx == 0 else k0
        if self.vres == "gated":
            gv = 2.0 * torch.sigmoid(self.v0_gate(x)).unsqueeze(-1)
            lv = lam["v"].to(v.dtype).view(1, 1, -1, 1)
            lv0 = lam["v0"].to(v.dtype).view(1, 1, -1, 1)
            v = lv * v + lv0 * (gv * v0)
        if self.kres:
            lk = lam["k"].to(k.dtype).view(1, 1, -1, 1)
            lk0 = lam["k0"].to(k.dtype).view(1, 1, -1, 1)
            k = lk * k + lk0 * k0
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if lam is not None and "qg" in lam:
            q = rms_norm(q) * lam["qg"].view(1, 1, self.n_head, self.qk_dim).to(q.dtype)
            k = rms_norm(k) * lam["kg"].view(1, 1, self.n_kv_head, self.qk_dim).to(k.dtype)
        elif lam is not None and "qk" in lam:
            q = rms_norm(q) * lam["qk"].view(1, 1, self.n_head, 1).to(q.dtype)
            k = rms_norm(k)
        else:
            q = rms_norm(q) * self.qk_mul
            k = rms_norm(k) * self.qk_mul
        if doc_qk is not None:
            dq, dk = doc_qk
            q = torch.cat([q, dq.expand(B, T, self.n_head, 2)], dim=-1)
            k = torch.cat([k, dk.expand(B, T, self.n_kv_head, 2)], dim=-1)
        if self.mix_windows is not None:
            ys = []
            for a, b, w in self.mix_windows:
                ys.append(flash_attn_func(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], causal=True, window_size=(w, 0)))
            y = torch.cat(ys, dim=2) if len(ys) > 1 else ys[0]
        else:
            y = flash_attn_func(q, k, v, causal=True, window_size=self.window_size)
        if self.c_gate is not None:
            g = 2.0 * torch.sigmoid(self.c_gate(x))
            y = y.reshape(B, T, self.n_head, self.gates, self.head_dim // self.gates)
            y = (y * g.view(B, T, self.n_head, self.gates, 1)).reshape(B, T, -1)
        else:
            y = y.contiguous().view(B, T, -1)
        if canon_out is not None:
            y = apply_shift3(y, canon_out.view(3, -1), masks)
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

    def forward(self, x, cos_sin, v0=None, k0=None, lam=None, canon_w=None, masks=None, doc_qk=None, nw=None):
        nw1 = None if nw is None else nw[0]
        nw2 = None if nw is None else nw[1]
        cqkv = None if canon_w is None else canon_w[0]
        cout = None if canon_w is None else canon_w[1]
        cmlp = None if canon_w is None else canon_w[2]
        a, v0, k0 = self.attn(rms_norm(x, nw1), cos_sin, v0=v0, k0=k0, lam=lam,
                              canon_qkv=cqkv, canon_out=cout, masks=masks, doc_qk=doc_qk)
        x = x + a
        h = rms_norm(x, nw2)
        if cmlp is not None:
            h = apply_shift3(h, cmlp.view(3, -1), masks)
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
        n, d = config.n_layer, config.n_embd
        self.resid_lambdas = nn.Parameter(torch.ones(n))
        self.x0_lambdas = nn.Parameter(torch.zeros(n))
        attn0 = self.transformer.h[0].attn
        kv_mult = config.n_kv_head if config.kvres_head > 0 else 1
        self.v_lambdas = nn.Parameter(torch.ones(n * kv_mult)) if config.vres == "gated" else None
        self.v0_lambdas = nn.Parameter(torch.zeros(n * kv_mult)) if config.vres == "gated" else None
        self.k_lambdas = nn.Parameter(torch.ones(n * kv_mult)) if config.kres > 0 else None
        self.k0_lambdas = nn.Parameter(torch.zeros(n * kv_mult)) if config.kres > 0 else None
        if config.qk_scale == 1:
            self.qk_scales = nn.Parameter(torch.ones(n * config.n_head))
            self.q_gain = None
            self.k_gain = None
        elif config.qk_scale == 2:
            self.qk_scales = None
            self.q_gain = nn.Parameter(torch.ones(_pad8(n * attn0.q_out)))
            self.k_gain = nn.Parameter(torch.ones(_pad8(n * attn0.k_out)))
        else:
            self.qk_scales = None
            self.q_gain = None
            self.k_gain = None
        if config.canon in ("qkv_mlp", "qkv_out_mlp"):
            self.qkv_shift_len = 3 * (attn0.q_out + attn0.k_out + attn0.v_out)
            self.out_shift_len = 3 * d if config.canon == "qkv_out_mlp" else 0
            self.mlp_shift_len = 3 * d
            self.shift_stride = self.qkv_shift_len + self.out_shift_len + self.mlp_shift_len
            self.canon_shifts = nn.Parameter(torch.zeros(_pad8(n * self.shift_stride)))
        else:
            self.qkv_shift_len = 0
            self.out_shift_len = 0
            self.mlp_shift_len = 0
            self.shift_stride = 0
            self.canon_shifts = None
        self.smear_weight = nn.Parameter(torch.zeros(_pad8(d))) if config.smear > 0 else None
        self.norm_weights = nn.Parameter(torch.ones(_pad8((2 * n + 1) * d))) if config.norm_weight > 0 else None
        self.n_skip = n // 2 if config.unet > 0 else 0
        # (n,) like resid_lambdas: the fused AdamW step is compiled per shape, and new shapes would add recompiles
        self.skip_weights = nn.Parameter(torch.ones(n)) if self.n_skip > 0 else None
        self.backout_layer = (2 * n) // 3 if config.backout > 0 else -1
        self.backout_lambda = nn.Parameter(torch.zeros(n)) if config.backout > 0 else None
        self.rotary_seq_len = config.sequence_len * 2
        raw_rot = int(round(attn0.qk_dim * config.rope_frac))
        self.rotary_dim = max(2, min(attn0.qk_dim, (raw_rot // 2) * 2))
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.rotary_dim, base=config.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if config.local_rope_base > 0:
            lcos, lsin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.rotary_dim,
                                                            base=config.local_rope_base)
            self.register_buffer("local_cos", lcos, persistent=False)
            self.register_buffer("local_sin", lsin, persistent=False)
        else:
            self.local_cos = None
            self.local_sin = None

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
                torch.nn.init.zeros_(block.attn.c_gate.weight)
            if block.attn.v0_gate is not None:
                torch.nn.init.zeros_(block.attn.v0_gate.weight)
        n = cfg.n_layer
        for i in range(n):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n - 1, 1))
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n - 1, 1))
        kv_mult = cfg.n_kv_head if cfg.kvres_head > 0 else 1
        if cfg.vres == "gated":
            self.v_lambdas.fill_(1.0)
            self.v0_lambdas.fill_(0.4)
            self.v0_lambdas.data[:kv_mult] = 0.0
        if self.k_lambdas is not None:
            self.k_lambdas.fill_(1.0)
            self.k0_lambdas.fill_(0.2)
            self.k0_lambdas.data[:kv_mult] = 0.0
        a0 = self.transformer.h[0].attn
        if self.qk_scales is not None:
            self.qk_scales.fill_(1.44 * a0.head_dim / a0.qk_dim)
        if self.q_gain is not None:
            g0 = 1.2 * (a0.head_dim / a0.qk_dim) ** 0.5
            self.q_gain.fill_(g0)
            self.k_gain.fill_(g0)
        if self.canon_shifts is not None:
            self.canon_shifts.zero_()
        if self.smear_weight is not None:
            self.smear_weight.zero_()
        if self.norm_weights is not None:
            self.norm_weights.fill_(1.0)
        if self.skip_weights is not None:
            self.skip_weights.fill_(cfg.unet_init)
        if self.backout_lambda is not None:
            self.backout_lambda.zero_()
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.rotary_dim, base=cfg.rope_base)
        self.cos, self.sin = cos, sin
        if cfg.local_rope_base > 0:
            lcos, lsin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.rotary_dim,
                                                            base=cfg.local_rope_base)
            self.local_cos, self.local_sin = lcos, lsin

    def _precompute_rotary_embeddings(self, seq_len, head_dim, device=None, base=None):
        if device is None:
            device = self.transformer.wte.weight.device
        if base is None:
            base = self.config.rope_base
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().to(COMPUTE_DTYPE), freqs.sin().to(COMPUTE_DTYPE)
        return cos[None, :, None, :], sin[None, :, None, :]

    def param_counts(self):
        """N (the scaling parameter count) = parameters in matrix multiplies, output layer included, input
        embedding lookups excluded. A tied table counts once, as the output matmul."""
        head = self.lm_head.weight.numel()
        blocks = sum(p.numel() for p in self.transformer.h.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"N": blocks + head, "lm_head": head, "blocks": blocks, "total": total}

    def _layer_scalars(self, i):
        cfg = self.config
        lam = {}
        kv_mult = cfg.n_kv_head if cfg.kvres_head > 0 else 1
        if cfg.vres == "gated":
            lam["v"] = self.v_lambdas[i * kv_mult:(i + 1) * kv_mult]
            lam["v0"] = self.v0_lambdas[i * kv_mult:(i + 1) * kv_mult]
        if self.k_lambdas is not None:
            lam["k"] = self.k_lambdas[i * kv_mult:(i + 1) * kv_mult]
            lam["k0"] = self.k0_lambdas[i * kv_mult:(i + 1) * kv_mult]
        if self.qk_scales is not None:
            lam["qk"] = self.qk_scales[i * cfg.n_head:(i + 1) * cfg.n_head]
        if self.q_gain is not None:
            a0 = self.transformer.h[0].attn
            lam["qg"] = self.q_gain[i * a0.q_out:(i + 1) * a0.q_out]
            lam["kg"] = self.k_gain[i * a0.k_out:(i + 1) * a0.k_out]
        return lam if lam else None

    def forward(self, idx, targets=None, loss_reduction="mean"):
        cfg = self.config
        B, T = idx.size()
        d = cfg.n_embd
        n = cfg.n_layer
        cos_sin_global = (self.cos[:, :T], self.sin[:, :T])
        cos_sin_local = (self.local_cos[:, :T], self.local_sin[:, :T]) if self.local_cos is not None else cos_sin_global
        need_masks = (self.canon_shifts is not None) or (self.smear_weight is not None)
        masks = make_shift_masks(idx, COMPUTE_DTYPE) if need_masks else None
        doc_qk = None
        if cfg.doc_iso > 0:
            doc = torch.cumsum((idx == BOS_ID).to(torch.float32), dim=1).clamp(max=255.0)
            p = (doc * cfg.doc_iso).to(COMPUTE_DTYPE)
            ones = torch.ones_like(p)
            doc_qk = (
                torch.stack((-p, ones), dim=-1).unsqueeze(2),
                torch.stack((ones, p), dim=-1).unsqueeze(2),
            )
        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        x = rms_norm(x)
        if self.smear_weight is not None:
            x = apply_shift1(x, self.smear_weight[:d], masks[0])
        x0 = x
        v0 = k0 = None
        skips = []
        x_back = None
        for i, block in enumerate(self.transformer.h):
            if self.skip_weights is not None and i >= n - self.n_skip:
                x = x + self.skip_weights[n - 1 - i].to(x.dtype) * skips.pop()
            if i == self.backout_layer:
                x_back = x
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            canon_w = None
            if self.canon_shifts is not None:
                w = self.canon_shifts[i * self.shift_stride:(i + 1) * self.shift_stride]
                a = self.qkv_shift_len
                b = a + self.out_shift_len
                canon_w = (w[:a], w[a:b] if self.out_shift_len > 0 else None, w[b:])
            nw = None
            if self.norm_weights is not None:
                nw = (self.norm_weights[2 * i * d:(2 * i + 1) * d],
                      self.norm_weights[(2 * i + 1) * d:(2 * i + 2) * d])
            cs = cos_sin_local if block.attn.is_local else cos_sin_global
            x, v0, k0 = block(x, cs, v0=v0, k0=k0, lam=self._layer_scalars(i),
                              canon_w=canon_w, masks=masks, doc_qk=doc_qk, nw=nw)
            if self.skip_weights is not None and i < self.n_skip:
                skips.append(x)
        if x_back is not None:
            x = x - self.backout_lambda[0].to(x.dtype) * x_back
        final_nw = self.norm_weights[2 * n * d:(2 * n + 1) * d] if self.norm_weights is not None else None
        x = rms_norm(x, final_nw)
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
    if not config.untie:
        model.lm_head.weight = model.transformer.wte.weight
    model.init_weights()
    return model


def config_for_depth(depth, aspect=64, head_dim=128, seq_len=2048, vocab=32768, **kwargs):
    """nanochat sizing: model_dim = depth * aspect, rounded up to a multiple of head_dim."""
    dim = ((depth * aspect + head_dim - 1) // head_dim) * head_dim
    heads = dim // head_dim
    return GPTConfig(sequence_len=seq_len, vocab_size=vocab, n_layer=depth, n_head=heads, n_kv_head=heads,
                     n_embd=dim, **kwargs)
