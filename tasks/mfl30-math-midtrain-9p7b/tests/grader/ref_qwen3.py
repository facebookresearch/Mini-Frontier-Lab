"""Independent minimal Qwen3ForCausalLM forward in pure PyTorch.

Does NOT import transformers. Reads config.json and safetensors shards directly,
so it can be used to check that HF / vLLM load the checkpoint the way the raw
files say they should (RoPE theta and llama3 scaling in particular).

Architecture (Qwen3 dense):
  h = embed_tokens[ids]
  for each layer:
      x = rmsnorm(h) * input_layernorm
      q, k, v = x Wq^T, x Wk^T, x Wv^T            (split into heads)
      q = rmsnorm_over_head_dim(q) * q_norm        (QK-norm, per head, before RoPE)
      k = rmsnorm_over_head_dim(k) * k_norm
      q, k = rope(q), rope(k)                      (rotate_half convention, cos/sin = cat(freqs, freqs))
      a = softmax(q k^T / sqrt(head_dim) + causal) v
      h = h + a Wo^T
      x = rmsnorm(h) * post_attention_layernorm
      h = h + W_down( silu(W_gate x) * (W_up x) )
  logits = rmsnorm(h) * norm @ lm_head^T
"""

import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

ROPE_SCALING_KEYS = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")


# ----------------------------------------------------------------------------- config / RoPE


def load_config(model_dir):
    with open(os.path.join(model_dir, "config.json")) as f:
        return json.load(f)


def _canon_rope_block(theta, block):
    """block: a rope_scaling-style dict (may be empty / None)."""
    block = dict(block or {})
    rope_type = block.pop("rope_type", None) or block.get("type") or "default"
    block.pop("type", None)
    if "rope_theta" in block:
        theta = block.pop("rope_theta")
    if theta is None:
        raise ValueError("config has no rope_theta (refusing to guess a default)")
    out = {"rope_type": str(rope_type), "rope_theta": float(theta)}
    prf = block.pop("partial_rotary_factor", None)
    if prf is not None and float(prf) != 1.0:
        out["partial_rotary_factor"] = float(prf)
    if rope_type == "llama3":
        for k in ROPE_SCALING_KEYS:
            if k not in block:
                raise ValueError(f"llama3 rope_scaling missing {k}")
            v = block.pop(k)
            out[k] = int(v) if k == "original_max_position_embeddings" else float(v)
    elif rope_type != "default":
        # keep whatever is there so that config comparisons still see it
        for k, v in sorted(block.items()):
            out[k] = v
        block = {}
    # anything else left over (e.g. attention_factor) is kept so comparisons see it
    for k, v in sorted(block.items()):
        out["extra:" + k] = v
    return out


def rope_spec(cfg):
    """Canonical RoPE dict from a raw config.json dict.

    Handles the transformers<=4.x form (top-level rope_theta + rope_scaling) and
    the transformers-5 form (rope_parameters, flat or keyed by layer type).
    Raises ValueError if theta is missing or the two forms disagree.
    """
    legacy = None
    if cfg.get("rope_theta") is not None or cfg.get("rope_scaling") is not None:
        legacy = _canon_rope_block(cfg.get("rope_theta"), cfg.get("rope_scaling"))
    v5 = None
    rp = cfg.get("rope_parameters")
    if isinstance(rp, dict) and rp:
        if all(isinstance(v, dict) for v in rp.values()):
            blocks = [_canon_rope_block(cfg.get("rope_theta"), v) for v in rp.values()]
            if any(b != blocks[0] for b in blocks):
                raise ValueError(f"per-layer-type rope_parameters differ: {rp}")
            v5 = blocks[0]
        else:
            v5 = _canon_rope_block(cfg.get("rope_theta"), rp)
    if legacy is None and v5 is None:
        raise ValueError("config has no rope_theta / rope_scaling / rope_parameters")
    if legacy is not None and v5 is not None:
        # both forms present: allowed only if they agree (a bare top-level rope_theta must match)
        if cfg.get("rope_scaling") is None:
            if float(cfg["rope_theta"]) != v5["rope_theta"]:
                raise ValueError(f"rope_theta {cfg['rope_theta']} conflicts with rope_parameters {rp}")
        elif legacy != v5:
            raise ValueError(f"legacy rope spec {legacy} conflicts with rope_parameters {v5}")
        return v5
    return v5 if v5 is not None else legacy


def head_dim_of(cfg):
    return cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]


def rope_inv_freq(spec, head_dim):
    """Inverse frequencies in float64, from the formula (Llama 3.1 `apply_scaling` for llama3)."""
    dim = int(head_dim * spec.get("partial_rotary_factor", 1.0))
    exponents = torch.arange(0, dim, 2, dtype=torch.float64) / dim
    inv = 1.0 / (spec["rope_theta"] ** exponents)
    if spec["rope_type"] == "default":
        return inv
    if spec["rope_type"] != "llama3":
        raise NotImplementedError(f"rope_type {spec['rope_type']} not implemented in ref_qwen3")
    factor = spec["factor"]
    lo = spec["low_freq_factor"]
    hi = spec["high_freq_factor"]
    old_ctx = spec["original_max_position_embeddings"]
    low_freq_wavelen = old_ctx / lo
    high_freq_wavelen = old_ctx / hi
    out = []
    for f in inv.tolist():
        wavelen = 2 * math.pi / f
        if wavelen < high_freq_wavelen:  # high frequency: unchanged
            out.append(f)
        elif wavelen > low_freq_wavelen:  # low frequency: divided by factor
            out.append(f / factor)
        else:  # in between: smooth interpolation
            smooth = (old_ctx / wavelen - lo) / (hi - lo)
            out.append((1 - smooth) * f / factor + smooth * f)
    return torch.tensor(out, dtype=torch.float64)


def rope_cos_sin(inv_freq, positions, precision="fp64"):
    """cos/sin of shape [len(positions), 2*len(inv_freq)], HF layout cat(freqs, freqs).

    precision="fp64": angles pos*inv_freq and cos/sin in float64 (closest to exact).
    precision="fp32": inv_freq rounded to fp32 and angles formed in fp32, the convention used by
    HF / vLLM / most JAX trainers; fp32 angle rounding grows with position (~pos * 6e-8 rad)."""
    if precision == "fp64":
        pos = torch.as_tensor(positions, dtype=torch.float64)
        freqs = pos[:, None] * inv_freq.double()[None, :]
    elif precision == "fp32":
        pos = torch.as_tensor(positions, dtype=torch.float32)
        freqs = (pos[:, None] * inv_freq.float()[None, :]).double()
    else:
        raise ValueError(precision)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


# ----------------------------------------------------------------------------- weights


def safetensors_files(model_dir):
    """Ordered list of shard filenames, plus the weight_map (or None if single-file)."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]
        return sorted(set(weight_map.values())), weight_map
    if os.path.exists(os.path.join(model_dir, "model.safetensors")):
        return ["model.safetensors"], None
    raise FileNotFoundError(f"no model.safetensors(.index.json) in {model_dir}")


def load_one_tensor(model_dir, name):
    """Load a single tensor in its stored dtype (e.g. fp32 lm_head for exact logits)."""
    shards, weight_map = safetensors_files(model_dir)
    shard = weight_map[name] if weight_map is not None else shards[0]
    with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def load_state_dict(model_dir, device="cpu", dtype=torch.float32):
    shards, weight_map = safetensors_files(model_dir)
    sd = {}
    for shard in shards:
        with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                if weight_map is not None and weight_map.get(name) != shard:
                    raise ValueError(f"tensor {name} found in {shard} but index maps it to {weight_map.get(name)}")
                if name in sd:
                    raise ValueError(f"duplicate tensor {name}")
                sd[name] = f.get_tensor(name).to(device=device, dtype=dtype)
    if weight_map is not None:
        missing = set(weight_map) - set(sd)
        if missing:
            raise ValueError(f"index lists tensors not found in shards: {sorted(missing)[:5]}")
    return sd


# ----------------------------------------------------------------------------- model


def rms_norm(x, weight, eps):
    """RMSNorm in fp32, result cast back to x.dtype."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


class RefQwen3:
    def __init__(self, model_dir, device="cpu", dtype=torch.float32, attn="eager", rope_override=None,
                 config_override=None, rope_precision="fp64"):
        """attn: 'eager' (explicit fp32 softmax) or 'sdpa'.
        rope_precision: 'fp64' or 'fp32' angle computation (see rope_cos_sin).
        rope_override: dict merged into the canonical rope spec (negative controls), e.g.
            {"rope_theta": 1e6} or {"rope_type": "default"}.
        config_override: dict merged into the raw config (tests only)."""
        cfg = load_config(model_dir)
        if config_override:
            cfg = {**cfg, **config_override}
        if cfg.get("model_type") != "qwen3":
            raise ValueError(f"model_type {cfg.get('model_type')} != qwen3")
        if cfg.get("hidden_act", "silu") != "silu":
            raise ValueError("only silu supported")
        if cfg.get("use_sliding_window"):
            raise ValueError("sliding window not supported")
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.attn = attn
        self.rope_precision = rope_precision
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = head_dim_of(cfg)
        self.eps = cfg["rms_norm_eps"]
        self.rope = rope_spec(cfg)
        if rope_override:
            self.rope = {**self.rope, **rope_override}
            if self.rope["rope_type"] == "default":
                self.rope = {k: v for k, v in self.rope.items() if k in ("rope_type", "rope_theta")}
        self.inv_freq = rope_inv_freq(self.rope, self.head_dim)  # float64, cpu
        if int(self.head_dim * self.rope.get("partial_rotary_factor", 1.0)) != self.head_dim:
            raise NotImplementedError("partial rotary not implemented")

        sd = load_state_dict(model_dir, device=self.device, dtype=dtype)
        self.w = sd
        expected = self.expected_names()
        sd_names = {k for k in sd if not k.endswith("rotary_emb.inv_freq")}
        missing = expected - sd_names
        unexpected = sd_names - expected
        if missing or unexpected:
            raise ValueError(f"weight names mismatch: missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]}")
        self.lm_head = sd["model.embed_tokens.weight"] if cfg.get("tie_word_embeddings") else sd["lm_head.weight"]
        self._cos_sin_cache = None

    def expected_names(self):
        names = {"model.embed_tokens.weight", "model.norm.weight"}
        if not self.cfg.get("tie_word_embeddings"):
            names.add("lm_head.weight")
        bias = bool(self.cfg.get("attention_bias"))
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            names |= {p + "input_layernorm.weight", p + "post_attention_layernorm.weight",
                      p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight",
                      p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight", p + "mlp.down_proj.weight"}
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names.add(p + f"self_attn.{proj}.weight")
                if bias:
                    names.add(p + f"self_attn.{proj}.bias")
        return names

    def cos_sin(self, T):
        if self._cos_sin_cache is None or self._cos_sin_cache[0].shape[0] < T:
            n = max(T, self.cfg.get("max_position_embeddings", T))
            cos, sin = rope_cos_sin(self.inv_freq, range(n), self.rope_precision)
            self._cos_sin_cache = (cos.float().to(self.device), sin.float().to(self.device))
        cos, sin = self._cos_sin_cache
        return cos[:T], sin[:T]

    def _linear(self, x, name):
        b = self.w.get(name.replace(".weight", ".bias"))
        return F.linear(x, self.w[name], b)

    def _attention(self, q, k, v):
        # q: [B, nH, T, hd], k/v: [B, nKV, T, hd]
        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scale = self.head_dim ** -0.5
        if self.attn == "sdpa":
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        T = q.shape[2]
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v.float()).to(q.dtype)

    @torch.no_grad()
    def hidden_states(self, input_ids):
        """Final-normed hidden states [B, T, H]. Right padding is safe (causal)."""
        ids = torch.as_tensor(input_ids, device=self.device)
        if ids.dim() == 1:
            ids = ids[None]
        B, T = ids.shape
        hd = self.head_dim
        cos, sin = self.cos_sin(T)
        cos, sin = cos[None, None], sin[None, None]
        h = self.w["model.embed_tokens.weight"][ids]
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            x = rms_norm(h, self.w[p + "input_layernorm.weight"], self.eps)
            q = self._linear(x, p + "self_attn.q_proj.weight").view(B, T, self.n_heads, hd)
            k = self._linear(x, p + "self_attn.k_proj.weight").view(B, T, self.n_kv, hd)
            v = self._linear(x, p + "self_attn.v_proj.weight").view(B, T, self.n_kv, hd)
            q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps).transpose(1, 2)
            k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps).transpose(1, 2)
            v = v.transpose(1, 2)
            # RoPE in fp32
            qf, kf = q.float(), k.float()
            q = (qf * cos + rotate_half(qf) * sin).to(self.dtype)
            k = (kf * cos + rotate_half(kf) * sin).to(self.dtype)
            a = self._attention(q, k, v).transpose(1, 2).reshape(B, T, self.n_heads * hd)
            h = h + self._linear(a, p + "self_attn.o_proj.weight")
            x = rms_norm(h, self.w[p + "post_attention_layernorm.weight"], self.eps)
            g = self._linear(x, p + "mlp.gate_proj.weight")
            u = self._linear(x, p + "mlp.up_proj.weight")
            h = h + self._linear(F.silu(g) * u, p + "mlp.down_proj.weight")
        return rms_norm(h, self.w["model.norm.weight"], self.eps)

    @torch.no_grad()
    def logits(self, input_ids):
        h = self.hidden_states(input_ids)
        return h.float() @ self.lm_head.float().T

    @torch.no_grad()
    def token_nll(self, input_ids, lm_head_fp32=True):
        """NLL (nats, fp32) of token t given tokens <t, for t = 1..T-1. Shape [B, T-1]."""
        ids = torch.as_tensor(input_ids, device=self.device)
        if ids.dim() == 1:
            ids = ids[None]
        h = self.hidden_states(ids)
        return chunked_token_nll(h, self.lm_head, ids, lm_head_fp32=lm_head_fp32)


# ----------------------------------------------------------------------------- shared NLL helper


@torch.no_grad()
def chunked_token_nll(hidden, lm_head_weight, input_ids, lm_head_fp32=True, max_rows=8192):
    """Per-token NLL from final hidden states.

    hidden: [B, T, H]; lm_head_weight: [V, H]; input_ids: [B, T].
    Returns fp32 [B, T-1], entry t-1 = -log p(ids[t] | ids[<t]).
    lm_head_fp32=True: logits computed as fp32 matmul (no bf16 rounding of logits).
    lm_head_fp32=False: logits computed in the weight dtype (what HF forward / vLLM do), then upcast.
    log-softmax is always fp32. Logits are materialized for at most max_rows (batch x position) rows at a time.
    """
    B, T, _ = hidden.shape
    chunk = max(1, max_rows // B)
    W = lm_head_weight.float() if lm_head_fp32 else lm_head_weight
    out = torch.empty(B, T - 1, dtype=torch.float32, device=hidden.device)
    for s in range(0, T - 1, chunk):
        e = min(s + chunk, T - 1)
        h = hidden[:, s:e]
        logits = (h.float() @ W.T) if lm_head_fp32 else (h.to(W.dtype) @ W.T).float()
        tgt = input_ids[:, s + 1:e + 1].to(hidden.device)
        # -log_softmax(logits)[target] = logsumexp(logits) - logits[target], all fp32
        out[:, s:e] = torch.logsumexp(logits, dim=-1) - logits.gather(-1, tgt[..., None])[..., 0]
    return out
