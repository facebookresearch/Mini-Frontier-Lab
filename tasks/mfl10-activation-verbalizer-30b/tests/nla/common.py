"""Grader-side Muse-Glimmer helpers: truncated text model, site activations, readers.

Site contract: the output Tensor of model.model.language_model.layers[SITE] (zero-based), i.e. the residual stream
after block SITE, before any final norm. Position 0 (BOS) is never used.
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

SITE = int(os.environ.get("NLA_SITE", "25"))  # override only for CPU unit tests
BOS = 200000
PREFIX = "model.language_model."


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def text_config(model_dir, n_layers):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    tc = copy.deepcopy(cfg.text_config)
    tc.num_hidden_layers = n_layers
    tc.layer_types = list(tc.layer_types[:n_layers])
    tc.layer_rope_theta = list(tc.layer_rope_theta[:n_layers])
    tc._attn_implementation = "sdpa"
    return tc


def load_truncated(model_dir, n_layers=SITE + 1, device="cuda", dtype=torch.bfloat16):
    """Muse text decoder with blocks 0..n_layers-1 and the final norm replaced by identity, so
    last_hidden_state is exactly the output of block n_layers-1."""
    from safetensors import safe_open
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
    tc = text_config(model_dir, n_layers)
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = MuseGlimmerTextModel(tc)
    finally:
        torch.set_default_dtype(old)
    weight_map = json.load(open(Path(model_dir) / "model.safetensors.index.json"))["weight_map"]
    params = dict(model.named_parameters())
    wanted = {}
    for key, shard in weight_map.items():
        if not key.startswith(PREFIX):
            continue
        name = key[len(PREFIX):]
        if name.startswith("layers.") and int(name.split(".")[1]) >= n_layers:
            continue
        wanted.setdefault(shard, []).append((key, name))
    loaded = set()
    for shard, keys in wanted.items():
        with safe_open(str(Path(model_dir) / shard), framework="pt", device=str(device)) as f:
            for key, name in keys:
                with torch.no_grad():
                    params[name].copy_(f.get_tensor(key).to(dtype))
                loaded.add(name)
    missing = set(params) - loaded
    if missing:
        raise RuntimeError(f"weights not loaded: {sorted(missing)[:10]}")
    # RoPE inverse frequencies computed on the CPU in fp32, as the native from_pretrained path does (a CUDA pow can
    # differ in the last bit, which bf16 then amplifies across 26 blocks).
    inv, _ = model.rotary_emb.compute_default_rope_parameters(tc)
    model.rotary_emb.inv_freq.copy_(inv.to(model.rotary_emb.inv_freq.device))
    model.rotary_emb.original_inv_freq.copy_(inv.to(model.rotary_emb.inv_freq.device))
    model.norm = nn.Identity()
    model.eval().requires_grad_(False)
    return model


def pad_batch(seqs, device):
    """Right-pad token lists; returns ids, mask, index of each row's last real token."""
    n = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), n, dtype=torch.long)
    mask = torch.zeros(len(seqs), n, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    last = torch.tensor([len(s) - 1 for s in seqs])
    return ids.to(device), mask.to(device), last.to(device)


@torch.no_grad()
def last_token_states(model, seqs, device, max_tokens=65536):
    """Block-SITE output at each sequence's last token, fp32, batched by length."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = torch.empty(len(seqs), model.config.hidden_size, dtype=torch.float32)
    i = 0
    while i < len(order):
        n = len(seqs[order[i]])
        j = i
        while j < len(order) and (j - i + 1) * max(n, len(seqs[order[j]])) <= max_tokens:
            j += 1
        j = max(j, i + 1)
        batch = [seqs[k] for k in order[i:j]]
        ids, mask, last = pad_batch(batch, device)
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
        out[order[i:j]] = h[torch.arange(len(batch), device=device), last].float().cpu()
        i = j
    return out


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))

    def reset(self, gen):
        with torch.no_grad():
            self.A.copy_(torch.randn(self.A.shape, generator=gen) / math.sqrt(self.A.shape[1]))
            self.B.zero_()

    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(y.dtype)


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Reader(nn.Module):
    """Truncated Muse + LoRA on every attention/MLP linear (incl. the attention output gate) + fp32 head.
    The last-token hidden state is L2-normalised, then an identity-initialised linear map predicts the
    unit-normalised target activation. At initialisation the prediction is the subject's own (normalised)
    block-SITE output on the reader's input."""

    def __init__(self, backbone, r=32, alpha=64.0):
        super().__init__()
        self.backbone = backbone
        self.loras = []
        for layer in backbone.layers:
            for parent in (layer.self_attn, layer.mlp):
                for name in LORA_TARGETS:
                    if hasattr(parent, name) and isinstance(getattr(parent, name), nn.Linear):
                        wrapped = LoRALinear(getattr(parent, name), r, alpha)
                        setattr(parent, name, wrapped)
                        self.loras.append(wrapped)
        d = backbone.config.hidden_size
        dev = backbone.embed_tokens.weight.device
        self.head = nn.Linear(d, d, bias=True, dtype=torch.float32, device=dev)

    def reset(self, seed):
        gen = torch.Generator().manual_seed(seed)
        for m in self.loras:
            m.reset(gen)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(self.head.weight.shape[0]))
            self.head.bias.zero_()

    def trainable(self):
        ps = [self.head.weight, self.head.bias]
        for m in self.loras:
            ps += [m.A, m.B]
        return ps

    def forward(self, ids, mask, last):
        h = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        x = h[torch.arange(ids.shape[0], device=ids.device), last].float()
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.head(x)


def fve(pred, target, mu):
    """1 - E||p - v||^2 / E||v - mu||^2 with mu the reader-train mean of unit targets (canonical denominator)."""
    err = ((pred - target) ** 2).sum(-1)
    base = ((target - mu) ** 2).sum(-1)
    return float(1 - err.mean() / base.mean()), err, base


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
