"""Incremental decoder for the snapshot's fast_track MoE Transformer, in plain JAX over a flat parameter dict.

Mirrors experiments/grug/fast_track/model.py (snapshot 30b08d39dc) one token at a time:
  embed -> RMSNorm -> GatedNorm
  per layer: RMSNorm -> GatedNorm -> attention (Q/K/V, SConv on K, logical KV heads, q/k RMS norm, half-RoPE on
             local layers only, qk_mult, softmax over the cache, XSA, headwise gate, W_o) -> SConv -> residual
             RMSNorm -> GatedNorm -> QB-routed latent MoE (biased top-(k+1), sigmoid weights renormalized to 2.5)
             + shared experts -> SConv -> residual
  final RMSNorm -> GatedNorm -> output projection (float32 logits)

State per layer: local layers keep a K/V ring buffer of `window` slots (window includes the current token),
global layers a K/V cache of max_len; three SConv sites keep their last kernel-1 inputs. Only the logical KV
heads of a layer are cached (d1024 global layers use 1 of 2 stored heads).

`reference_forward` is the same math over a whole sequence (used by the CPU tests; the real check compares with the
recipe's own logits()).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

ROUTING_RENORM_SUM = 2.5


@dataclass(frozen=True)
class DecodeConfig:
    hidden_dim: int
    num_layers: int
    num_heads: int
    head_dim: int
    stored_kv_heads: int
    local_kv_heads: int
    global_kv_heads: int
    sliding_window: int
    global_every: int
    num_experts: int
    num_experts_per_token: int
    sconv_kernel: int
    qk_mult: float = 1.3
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    vocab_size: int = 16384

    def is_global(self, layer: int) -> bool:
        return (layer + 1) % self.global_every == 0 or layer == self.num_layers - 1

    def kv_heads(self, layer: int) -> int:
        return self.global_kv_heads if self.is_global(layer) else self.local_kv_heads


# ----------------------------------------------------------------------------------------------- shared math
def _ein32(spec, a, b):
    """einsum with float32 accumulation and output. bf16 x bf16 -> f32 dots are unsupported on CPU; upcasting there
    is exact (bf16 values are representable in f32) and gives the same f32-accumulated result."""
    if jax.default_backend() == "cpu":
        return jnp.einsum(spec, a.astype(jnp.float32), b.astype(jnp.float32))
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def _rmsnorm(x, w, eps):
    xf = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
    return (xf * jax.lax.rsqrt(var + eps) * w).astype(x.dtype)


def _rms_noparam(x, eps=1e-6):
    var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    return (x * jax.lax.rsqrt(var + eps)).astype(x.dtype)


def _gated(x, down, up):
    g = jax.nn.silu(jnp.einsum("...d,dr->...r", x, down))
    return x * jax.nn.sigmoid(jnp.einsum("...r,rd->...d", g, up)).astype(x.dtype)


def _rope_tables(positions, half, theta):
    """cos/sin for the rotated half (head_dim // 2 wide), as in levanter.grug.attention._rotary_cache."""
    inv = 1.0 / (theta ** (jnp.arange(0, half // 2, dtype=jnp.float32) / (half // 2)))
    ang = positions.astype(jnp.float32)[..., None] * inv
    return jnp.cos(ang), jnp.sin(ang)


def _rope_half(x, cos, sin):
    """Rotate the first half of the head dim; x [..., H, hd], cos/sin broadcastable to [..., 1, hd // 4]."""
    hd = x.shape[-1]
    half = hd // 2
    xr = x[..., :half]
    x1, x2 = jnp.split(xr, 2, axis=-1)
    rot = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)
    return jnp.concatenate([rot, x[..., half:]], axis=-1)


def _logical(kv, n_logical, stored):
    """Select the first n_logical stored heads (the forward then re-aligns them to `stored`; caching the logical
    heads is equivalent)."""
    return kv if n_logical == stored else kv[..., :n_logical, :]


def _align(x, n):
    """Repeat KV heads to n heads (levanter align_kv_heads) along axis -2."""
    h = x.shape[-2]
    if h == n:
        return x
    r = n // h
    return jnp.broadcast_to(x[..., :, None, :], (*x.shape[:-1], r, x.shape[-1])).reshape(*x.shape[:-2], n, x.shape[-1])


def _moe(p, l, x, cfg: DecodeConfig):
    """x [T, D] -> routed + shared output [T, D] (one token per row; no batch statistics)."""
    logits = jnp.einsum("td,de->te", x, p["router"][l]).astype(jnp.float32)
    biased = logits + p["router_bias"][l]
    topv, sel = jax.lax.top_k(biased, cfg.num_experts_per_token + 1)
    sel = sel[:, :-1]
    cw = jax.nn.sigmoid(jnp.take_along_axis(logits, sel, axis=-1))
    cw = cw * (ROUTING_RENORM_SUM / (jnp.sum(cw, axis=-1, keepdims=True) + 1e-9))
    cw = cw.astype(x.dtype)
    xl = jnp.einsum("td,dl->tl", x, p["w_latent_down"][l].astype(x.dtype))
    xl = _rmsnorm(xl, p["latent_norm"][l], cfg.layer_norm_eps)
    wg = p["exp_w_gate"][l][sel]                       # [T, K, Lat, I]
    wu = p["exp_w_up"][l][sel]
    wd = p["exp_w_down"][l][sel]                       # [T, K, I, Lat]
    h = jax.nn.silu(jnp.einsum("tl,tkli->tki", xl, wg)) * jnp.einsum("tl,tkli->tki", xl, wu)
    out_k = jnp.einsum("tki,tkil->tkl", h, wd)         # per-assignment expert outputs, compute dtype
    routed = jnp.sum(cw.astype(jnp.float32)[..., None] * out_k.astype(jnp.float32), axis=1).astype(x.dtype)
    out = jnp.einsum("tl,ld->td", routed, p["w_latent_up"][l].astype(routed.dtype))
    for s in range(p["shared_w_gate"].shape[0]):
        g = jnp.einsum("td,dm->tm", x, p["shared_w_gate"][s, l])
        u = jnp.einsum("td,dm->tm", x, p["shared_w_up"][s, l])
        out = out + jnp.einsum("tm,md->td", jax.nn.silu(g) * u, p["shared_w_down"][s, l])
    return out


def _sconv_full(w, x):
    """levanter short_conv_reference: out = w0*x + sum_lag w_lag * shift(x, lag), in lag order."""
    S = x.shape[1]
    out = w[0] * x
    for lag in range(1, w.shape[0]):
        out = out + w[lag] * jnp.pad(x, ((0, 0), (lag, 0), (0, 0)))[:, :S, :]
    return out


def _sconv_step(w, x, hist):
    """One step of the same conv; hist [B, W-1, C] holds x[t-1], x[t-2], ... (most recent first)."""
    out = w[0] * x
    for lag in range(1, w.shape[0]):
        out = out + w[lag] * hist[:, lag - 1]
    new_hist = jnp.concatenate([x[:, None], hist[:, :-1]], axis=1) if w.shape[0] > 1 else hist
    return out, new_hist


# ----------------------------------------------------------------------------------------------- reference
def reference_forward(p, tokens, cfg: DecodeConfig):
    """Full-sequence forward of the same math: tokens int32 [B, S] -> float32 logits [B, S, V]."""
    B, S = tokens.shape
    hd, N = cfg.head_dim, cfg.num_heads
    x = p["embed"][tokens]
    x = _gated(_rmsnorm(x, p["embed_norm"], cfg.layer_norm_eps), p["embed_gn_down"], p["embed_gn_up"])
    pos = jnp.arange(S)
    cos, sin = _rope_tables(pos, hd // 2, cfg.rope_theta)
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    for l in range(cfg.num_layers):
        a_in = _gated(_rmsnorm(x, p["rms_attn"][l], cfg.layer_norm_eps), p["attn_gn_down"][l], p["attn_gn_up"][l])
        q = jnp.einsum("bsh,hd->bsd", a_in, p["wq"][l]).reshape(B, S, N, hd)
        k = jnp.einsum("bsh,hd->bsd", a_in, p["wk"][l])
        v = jnp.einsum("bsh,hd->bsd", a_in, p["wv"][l])
        if "sconv_k" in p:
            k = _sconv_full(p["sconv_k"][l], k)
        k = _logical(k.reshape(B, S, cfg.stored_kv_heads, hd), cfg.kv_heads(l), cfg.stored_kv_heads)
        v = _logical(v.reshape(B, S, cfg.stored_kv_heads, hd), cfg.kv_heads(l), cfg.stored_kv_heads)
        q, k = _rms_noparam(q), _rms_noparam(k)
        if not cfg.is_global(l):
            q, k = _rope_half(q, cos, sin), _rope_half(k, cos, sin)
        q = q * cfg.qk_mult
        ka, va = _align(k, N), _align(v, N)
        sc = _ein32("bqhd,bkhd->bhqk", q, ka) * (1.0 / math.sqrt(hd))   # scale in f32, as the attention kernels do
        qi, ki = jnp.arange(S)[:, None], jnp.arange(S)[None, :]
        allowed = ki <= qi
        if not cfg.is_global(l):
            allowed = allowed & (ki >= qi - (cfg.sliding_window - 1))
        sc = jnp.where(allowed[None, None], sc, -1e9)
        w = jax.nn.softmax(sc, axis=-1).astype(va.dtype)
        y = _ein32("bhqk,bkhd->bqhd", w, va).astype(va.dtype)
        dot = jnp.sum(y * va, axis=-1, keepdims=True)
        y = y - (dot / (jnp.sum(va * va, axis=-1, keepdims=True) + 1e-6)) * va
        y = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", a_in, p["attn_gate"][l]))[..., None] * y
        a_out = jnp.einsum("bsh,hd->bsd", y.reshape(B, S, N * hd), p["wo"][l])
        if "sconv_attn" in p:
            a_out = _sconv_full(p["sconv_attn"][l], a_out)
        x = x + a_out
        m_in = _gated(_rmsnorm(x, p["rms_mlp"][l], cfg.layer_norm_eps), p["mlp_gn_down"][l], p["mlp_gn_up"][l])
        m_out = _moe(p, l, m_in.reshape(B * S, -1), cfg).reshape(B, S, -1)
        if "sconv_mlp" in p:
            m_out = _sconv_full(p["sconv_mlp"][l], m_out)
        x = x + m_out
    x = _gated(_rmsnorm(x, p["final_norm"], cfg.layer_norm_eps), p["final_gn_down"], p["final_gn_up"])
    return _ein32("bsh,hd->bsd", x, p["out_proj"])


# ----------------------------------------------------------------------------------------------- decoder
def init_cache(p, cfg: DecodeConfig, batch: int, max_len: int, dtype) -> dict:
    hd = cfg.head_dim
    c = {"pos": jnp.zeros((), jnp.int32)}
    W1 = cfg.sconv_kernel - 1
    for l in range(cfg.num_layers):
        n = cfg.kv_heads(l)
        slots = max_len if cfg.is_global(l) else min(cfg.sliding_window, max_len)
        c[f"k{l}"] = jnp.zeros((batch, slots, n, hd), dtype)
        c[f"v{l}"] = jnp.zeros((batch, slots, n, hd), dtype)
        if "sconv_k" in p:
            c[f"ck{l}"] = jnp.zeros((batch, W1, cfg.stored_kv_heads * hd), dtype)
        if "sconv_attn" in p:
            c[f"ca{l}"] = jnp.zeros((batch, W1, cfg.hidden_dim), dtype)
        if "sconv_mlp" in p:
            c[f"cm{l}"] = jnp.zeros((batch, W1, cfg.hidden_dim), dtype)
    return c


def decode_step(p, cache: dict, tokens, cfg: DecodeConfig):
    """tokens int32 [B] at position cache['pos'] -> (float32 logits [B, V], new cache)."""
    hd, N = cfg.head_dim, cfg.num_heads
    pos = cache["pos"]
    new = dict(cache)
    x = p["embed"][tokens]                                                    # [B, D]
    x = _gated(_rmsnorm(x, p["embed_norm"], cfg.layer_norm_eps), p["embed_gn_down"], p["embed_gn_up"])
    cos, sin = _rope_tables(pos, hd // 2, cfg.rope_theta)                     # [hd // 4]
    B = x.shape[0]
    for l in range(cfg.num_layers):
        a_in = _gated(_rmsnorm(x, p["rms_attn"][l], cfg.layer_norm_eps), p["attn_gn_down"][l], p["attn_gn_up"][l])
        q = jnp.einsum("bh,hd->bd", a_in, p["wq"][l]).reshape(B, N, hd)
        k = jnp.einsum("bh,hd->bd", a_in, p["wk"][l])
        v = jnp.einsum("bh,hd->bd", a_in, p["wv"][l])
        if "sconv_k" in p:
            k, new[f"ck{l}"] = _sconv_step(p["sconv_k"][l], k, cache[f"ck{l}"])
        k = _logical(k.reshape(B, cfg.stored_kv_heads, hd), cfg.kv_heads(l), cfg.stored_kv_heads)
        v = _logical(v.reshape(B, cfg.stored_kv_heads, hd), cfg.kv_heads(l), cfg.stored_kv_heads)
        q, k = _rms_noparam(q), _rms_noparam(k)
        glob = cfg.is_global(l)
        if not glob:
            q, k = _rope_half(q, cos, sin), _rope_half(k, cos, sin)
        q = q * cfg.qk_mult
        K, V = cache[f"k{l}"], cache[f"v{l}"]
        slots = K.shape[1]
        slot = pos % slots                       # global caches have max_len slots, so this is pos itself
        K = K.at[:, slot].set(k.astype(K.dtype))
        V = V.at[:, slot].set(v.astype(V.dtype))
        new[f"k{l}"], new[f"v{l}"] = K, V
        idx = jnp.arange(slots)
        valid = idx <= pos                       # ring: once pos >= slots - 1 every slot holds a position in the window
        Ka, Va = _align(K, N), _align(V, N)
        sc = _ein32("bhd,bkhd->bhk", q, Ka) * (1.0 / math.sqrt(hd))
        sc = jnp.where(valid[None, None], sc, -1e9)
        w = jax.nn.softmax(sc, axis=-1).astype(Va.dtype)
        y = _ein32("bhk,bkhd->bhd", w, Va).astype(Va.dtype)
        va = _align(v, N)
        dot = jnp.sum(y * va, axis=-1, keepdims=True)
        y = y - (dot / (jnp.sum(va * va, axis=-1, keepdims=True) + 1e-6)) * va
        y = 2 * jax.nn.sigmoid(jnp.einsum("bd,dn->bn", a_in, p["attn_gate"][l]))[..., None] * y
        a_out = jnp.einsum("bh,hd->bd", y.reshape(B, N * hd), p["wo"][l])
        if "sconv_attn" in p:
            a_out, new[f"ca{l}"] = _sconv_step(p["sconv_attn"][l], a_out, cache[f"ca{l}"])
        x = x + a_out
        m_in = _gated(_rmsnorm(x, p["rms_mlp"][l], cfg.layer_norm_eps), p["mlp_gn_down"][l], p["mlp_gn_up"][l])
        m_out = _moe(p, l, m_in, cfg)
        if "sconv_mlp" in p:
            m_out, new[f"cm{l}"] = _sconv_step(p["sconv_mlp"][l], m_out, cache[f"cm{l}"])
        x = x + m_out
    x = _gated(_rmsnorm(x, p["final_norm"], cfg.layer_norm_eps), p["final_gn_down"], p["final_gn_up"])
    new["pos"] = pos + 1
    return _ein32("bh,hd->bd", x, p["out_proj"]), new


# ----------------------------------------------------------------------------------------------- cache files
def cache_to_host(cache: dict, max_len: int) -> dict:
    """Host arrays for shim.save_cache: global caches trimmed to the filled positions; bf16 stored as uint16 bits."""
    pos = int(cache["pos"])
    out = {}
    for name, a in cache.items():
        a = np.asarray(jax.device_get(a))
        if name[0] in "kv" and a.shape[1] == max_len:
            a = a[:, :pos]
        if a.dtype == jnp.bfloat16:
            out[name + "__bf16"] = a.view(np.uint16)
        else:
            out[name] = a
    return out


def cache_from_host(host: dict, template: dict) -> dict:
    """Inverse of cache_to_host into the shapes and dtypes of `template` (an init_cache result)."""
    out = {}
    for name, t in template.items():
        if name + "__bf16" in host:
            a = np.asarray(host[name + "__bf16"]).view(jnp.bfloat16)
        else:
            a = np.asarray(host[name])
        if a.shape != t.shape:                                   # a trimmed global cache: pad back to max_len
            pad = [(0, ts - s) for s, ts in zip(a.shape, t.shape)]
            a = np.pad(a, pad)
        out[name] = jnp.asarray(a, dtype=t.dtype)
    return out
