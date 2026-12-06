"""Row-parallel prefill and incremental evaluation using the same arithmetic."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from ..common.grouped_matmul import grouped_matmul, active_matmul
from ..common.linear import matrix, normalized as rms, remove_direction
from ..common.attention import causal_attention
from ..common.arithmetic import convolve, rotary, routed_sum
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from ..common import lexical, lexical_small, copying, links
from . import pointer, grouproute, style

F32 = jnp.float32
F16 = jnp.float16
HIGH = jax.lax.Precision.HIGHEST


def gated(x, down, up):
    return x * jax.nn.sigmoid(matrix(jax.nn.silu(matrix(x, down)), up))


def depth_mix(candidates, query):
    """Softmax over the embedding stream, the finished block pairs and the open pair, scaled by their count."""
    if len(candidates) == 1:
        return candidates[0]
    scores = matrix(rms(jnp.stack(candidates), 1., 1e-6), query)[..., 0] * (query.shape[0] ** -0.5)
    weight = list(jnp.exp(scores - jnp.max(scores, axis=0)))
    scale = len(candidates) / functools.reduce(jnp.add, weight)
    out = candidates[0] * (weight[0] * scale)[..., None]
    for candidate, w in zip(candidates[1:], weight[1:], strict=True):
        out = out + candidate * (w * scale)[..., None]
    return out


def embed(p, tokens, grams, recurrence):
    h = p["embed"][tokens].astype(grams.dtype) + matrix(grams, p["ngram_proj"])
    h = h + .25 * matrix(recurrence.astype(grams.dtype), p["recurrence_proj"])
    return gated(rms(h, p["embed_norm"], 1e-5), p["embed_down"], p["embed_up"])


def rope(x, position, theta):
    if jax.default_backend() == "gpu":
        return rotary(x, position, theta)
    half = x.shape[-1] // 2
    freq = theta ** (-jnp.arange(half // 2, dtype=jnp.float64) / (half // 2))
    phase = position.astype(jnp.float64)[..., None, None] * freq
    c, s = jnp.cos(phase), jnp.sin(phase)
    a, b = jnp.split(x[..., :half], 2, axis=-1)
    return jnp.concatenate([a * c - b * s, b * c + a * s, x[..., half:]], axis=-1)


def conv_full(x, taps):
    if jax.default_backend() == "gpu":
        return convolve(x, taps)
    x = x.astype(F16).astype(jnp.float64)
    length = x.shape[1]
    y = x * taps[0]
    for lag in range(1, taps.shape[0]):
        y = y + jnp.pad(x[:, :length-lag], ((0, 0), (lag, 0), (0, 0))) * taps[lag]
    return y


def conv_step(x, taps, history):
    current = x.astype(F16)
    if jax.default_backend() == "gpu":
        return convolve(x, taps, history), jnp.concatenate([current[:, None], history[:, :-1]], axis=1)
    y = current.astype(jnp.float64) * taps[0]
    for lag in range(1, taps.shape[0]):
        y = y + history[:, lag-1].astype(jnp.float64) * taps[lag]
    return y, jnp.concatenate([current[:, None], history[:, :-1]], axis=1)


def qkv(layer, inp, convolved_k, pos, global_layer, cfg):
    h = cfg.head_dim
    lead = inp.shape[:-1]
    kv_heads = cfg.global_kv_heads if global_layer else cfg.local_kv_heads
    q = matrix(inp, layer["wq"]).reshape(*lead, cfg.num_heads, h)
    k = convolved_k.reshape(*lead, cfg.stored_kv_heads, h)[..., :kv_heads, :]
    v = matrix(inp, layer["wv"]).reshape(*lead, cfg.stored_kv_heads, h)[..., :kv_heads, :]
    if global_layer:
        # The rotated half and the half that is matched one token later are normalized separately.
        q = rms(q.reshape(*lead, cfg.num_heads, 2, h // 2), 1., 1e-6).reshape(q.shape)
        k = rms(k.reshape(*lead, kv_heads, 2, h // 2), 1., 1e-6).reshape(k.shape)
    else:
        q, k = rms(q, 1., 1e-6), rms(k, 1., 1e-6)
    q, k = rope(q, pos, cfg.rope_theta), rope(k, pos, cfg.rope_theta)
    return q * layer["gain"].astype(F32)[:, None], k.astype(F16), v.astype(F16)


def delayed_half(k, pending=None):
    """A global key shows its unrotated half one position late; the first position sees zeros."""
    half = k.shape[-1] // 2
    if pending is None:
        pending = jnp.pad(k[:, :-1, :, half:], ((0, 0), (1, 0), (0, 0), (0, 0)))
    return jnp.concatenate([k[..., :half], pending], axis=-1)


def attended(q, k, v, allowed):
    # q [batch, queries, heads, dim], k and v [batch, slots, kv_heads, dim].
    # The prefill calls this on short query tiles, the decoder on one query.
    g = q.shape[-2] // k.shape[-2]
    q = q.reshape(*q.shape[:-2], k.shape[-2], g, q.shape[-1])
    scores = jnp.einsum("bthgd,bshd->bhgts", q, k.astype(q.dtype), precision=HIGH)
    scores = jnp.where(allowed[None, None, None], scores * (q.shape[-1] ** -0.5), -jnp.inf)
    prob = jax.nn.softmax(scores, axis=-1)
    value = jnp.einsum("bhgts,bshd->bthgd", prob, v.astype(q.dtype), precision=HIGH)
    return value.reshape(*value.shape[:-3], -1, value.shape[-1])


def attention_output(layer, inp, y, current_v, extra):
    v = jnp.repeat(current_v.astype(y.dtype), y.shape[-2] // current_v.shape[-2], axis=-2)
    y = (remove_direction(y, v) + extra) * (2. * jax.nn.sigmoid(matrix(inp, layer["attn_gate"])))[..., None]
    return matrix(y.reshape(*inp.shape[:-1], -1), layer["wo"])


def expert_answers(x, ids, layer):
    """Pack the active experts and use the same FP16-input, FP32-output dot for prefill and decoding."""
    tokens, top_k = ids.shape
    if x.shape[0] <= 64 and jax.default_backend() == "gpu":
        assignments = ids.reshape(-1)
        gate_up = active_matmul(x.reshape(-1, x.shape[-1]).astype(F16), layer["w_gate_up"], assignments, top_k if x.ndim == 2 else 1)
        gate, up = jnp.split(gate_up, 2, axis=-1)
        intermediate = (jax.nn.silu(gate) * up).astype(F16)
        out = active_matmul(intermediate, layer["w_down"], assignments, 1)
        return out.reshape(tokens, top_k, -1)
    size = ids.size
    experts = layer["w_down"].shape[0]
    order = jnp.argsort(ids.reshape(-1))
    positions = jnp.arange(size, dtype=jnp.int32)
    inverse = jnp.zeros_like(positions).at[order].set(positions)
    counts = jnp.bincount(ids.reshape(-1), length=experts)
    inputs = (x.astype(F16)[order // top_k] if x.ndim == 2 else x.reshape(-1, x.shape[-1]).astype(F16)[order])
    gate_up = grouped_matmul(inputs, layer["w_gate_up"], counts)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    act = gate.astype(jnp.float64) if jax.default_backend()=="cpu" else gate
    intermediate = (jax.nn.silu(act) * up).astype(F16)
    answers = grouped_matmul(intermediate, layer["w_down"], counts)
    return answers[inverse].reshape(tokens, top_k, -1)


def mlp(layer, x, tokens, grams, cfg):
    flat = x.reshape(-1, cfg.hidden_dim)
    logits = matrix(flat, layer["router"])
    if cfg.hidden_dim==1024:
        ids,_=grouproute.choose(logits + layer["bias"],cfg.num_experts_per_token,
                                bias=layer["bias"], mode=cfg.extra_group_mode)
    else:
        _,ids=jax.lax.top_k(logits + layer["bias"],cfg.num_experts_per_token)
    selected = jnp.take_along_axis(logits, ids, axis=-1)
    latent = rms(matrix(flat, layer["latent_down"]), layer["latent_norm"], cfg.layer_norm_eps)
    if cfg.private_dim:
        latent = grouproute.gather_private(latent, ids, cfg.num_experts, cfg.private_dim)
    expert_output = expert_answers(latent, ids, layer)
    if cfg.extra_group_mode in (3,4):
        weights = grouproute.marginal_weights(selected, logits + layer["bias"], ids, cfg.num_experts, cfg.extra_vote_weight, 4. if cfg.extra_group_mode==4 else 1.)
        weighted = expert_output * weights[..., None]
        combined = (grouproute.combine_private(weighted, ids, cfg.num_experts, cfg.private_dim)
                    if cfg.private_dim else weighted.sum(axis=1))
    elif cfg.private_dim and jax.default_backend() == "gpu":
        from ..common.arithmetic import private_routed_sum
        combined = private_routed_sum(expert_output, selected, ids, cfg.num_experts, cfg.private_dim, cfg.extra_vote_weight)
    elif cfg.private_dim:
        weights = jax.nn.sigmoid(selected) * jnp.where(jnp.arange(ids.shape[-1]) < 8, 1., cfg.extra_vote_weight)
        weights *= 2.5 / weights.sum(axis=-1, keepdims=True)
        combined = grouproute.combine_private(expert_output * weights[..., None], ids, cfg.num_experts, cfg.private_dim)
    elif jax.default_backend() == "gpu":
        combined = routed_sum(expert_output, selected,cfg.extra_vote_weight)
    else:
        weights = jax.nn.sigmoid(selected)*jnp.where(jnp.arange(cfg.num_experts_per_token)<8,1.,cfg.extra_vote_weight)
        weights *= 2.5 / weights.sum(axis=-1, keepdims=True)
        combined = (expert_output * weights[..., None]).sum(axis=1)
    routed = matrix(combined, layer["latent_up"]).reshape(x.shape)

    g, u = jnp.split(matrix(x, layer["shared_gate_up"]), 2, axis=-1)
    token_value = layer["token_value"][tokens].astype(F32)
    rank = token_value.shape[-1]
    if cfg.hidden_dim == 1024:
        u = jnp.concatenate((u[..., :rank]+token_value, u[..., rank:]), -1)
    else:
        end = rank + grams.shape[-1]
        scale = layer["gram_scale"].astype(F32)
        g = jnp.concatenate((g[..., :rank], g[..., rank:end]+grams*scale[0], g[..., end:]), -1)
        u = jnp.concatenate((u[..., :rank]+token_value, u[..., rank:end]+grams*scale[1], u[..., end:]), -1)
    return routed + matrix(jax.nn.silu(g) * u, layer["shared_down"])


def finish(p, x):
    h = gated(rms(x, p["out_norm"], 1e-5), p["out_down"], p["out_up"])
    return h.astype(F32) if jax.default_backend()=="cpu" else h


def vocabulary(p, h, features):
    ids, boosts = p["copy_head"](h, features)
    return copying.adjust_logits(matrix(h, p["head"]), ids, boosts)


def is_global(layer, cfg):
    return (layer + 1) % cfg.global_every == 0 or layer == cfg.num_layers - 1


def branch_inputs(layer, done, u, cfg):
    mixed = depth_mix(done if u is None else done + [u], layer["depth_attn"])
    return gated(rms(mixed, layer["attn_norm"], cfg.layer_norm_eps), layer["attn_down"], layer["attn_up"])


def mlp_inputs(layer, done, u, cfg):
    mixed = depth_mix(done + [u], layer["depth_mlp"])
    return gated(rms(mixed, layer["mlp_norm"], cfg.layer_norm_eps), layer["mlp_down"], layer["mlp_up"])


def prefill(p, rows, cfg):
    if jax.default_backend() == "cpu":
        with jax.enable_x64():
            return _prefill(p, rows, cfg)
    return _prefill(p, rows, cfg)


def _prefill(p, rows, cfg):
    length = rows.shape[1]
    pos = jnp.arange(length)
    tile = 64
    features = copying.row_features(rows)
    lex = lexical if cfg.hidden_dim == 1024 else lexical_small
    addresses = lex.row_indices(rows, p["ngram"].shape[0] // lex.BANKS)
    grams = p["ngram"][addresses].reshape(*rows.shape, -1).astype(jnp.float64 if jax.default_backend()=="cpu" else F32)
    done = [embed(p, rows, grams, features[-2])]
    u = None
    for i in range(cfg.num_layers):
        layer = jax.tree.map(lambda a: a[i], p["layers"])
        glob = is_global(i, cfg)
        a = branch_inputs(layer, done, u, cfg)
        raw_k = conv_full(matrix(a, layer["wk"]), layer["conv_k"])
        q, k, v = qkv(layer, a, raw_k, pos, glob, cfg)
        if glob:
            k = delayed_half(k)
        if jax.default_backend() == "gpu":
            y = causal_attention(q, k, v, jnp.array(0, jnp.int32), length if glob else cfg.sliding_window)
        else:
            def attend_tile(offset):
                t = jax.lax.dynamic_slice_in_dim(q, offset, tile, axis=1)
                query = offset + jnp.arange(tile)[:, None]
                allowed = pos[None] <= query
                if not glob:
                    allowed &= pos[None] > query - cfg.sliding_window
                return attended(t, k, v, allowed)
            y = jax.lax.map(attend_tile, jnp.arange(0, length, tile))
            y = y.transpose(1, 0, 2, 3, 4).reshape(q.shape)
        extra = links.evaluate(v, matrix(a, layer["link_gate"]), features[-1], jnp.int32(0), length if glob else cfg.sliding_window)
        out = conv_full(attention_output(layer, a, y, v, extra), layer["conv_attn"])
        u = out if u is None else u + out
        u = u + conv_full(mlp(layer, mlp_inputs(layer, done, u, cfg), rows, grams, cfg), layer["conv_mlp"])
        if i % 2:
            done, u = done + [u], None
    h = p["style"].row(finish(p, depth_mix(done, p["final_depth"])), rows, True)
    logits = vocabulary(p, h, features)
    return p["pointer"].row_logits(h, rows, logits,cfg.pattern_gain,cfg.pattern_keep)


def step(p, cache, tokens, cfg):
    if jax.default_backend() == "cpu":
        with jax.enable_x64():
            return _step(p, cache, tokens, cfg)
    return _step(p, cache, tokens, cfg)


def _step(p, cache, tokens, cfg):
    pos = cache["pos"]
    new = dict(cache)
    if cfg.hidden_dim == 1024:
        ids = lexical.indices(tokens, cache["previous"], cache["older"], p["ngram"].shape[0] // lexical.BANKS)
    else:
        third = jnp.where(pos>=3,cache["tokens"][:,jnp.maximum(pos-3,0)].astype(jnp.int32),lexical.VOCAB)
        ids = lexical_small.indices(tokens,cache["previous"],cache["older"],third,p["ngram"].shape[0]//lexical_small.BANKS)
    new["previous"], new["older"] = tokens, cache["previous"]
    history = cache["tokens"].at[:, pos].set(tokens.astype(jnp.uint16))
    features = copying.step_features(history, pos)
    grams = p["ngram"][ids].reshape(*tokens.shape, -1).astype(jnp.float64 if jax.default_backend()=="cpu" else F32)
    done = [embed(p, tokens, grams, features[-2])]
    u = None
    for i in range(cfg.num_layers):
        layers = p["layers"]
        layer = layers[i] if isinstance(layers, tuple) else jax.tree.map(lambda a: a[i], layers)
        glob = is_global(i, cfg)
        a = branch_inputs(layer, done, u, cfg)
        raw_k, new[f"ck{i}"] = conv_step(matrix(a, layer["wk"]), layer["conv_k"], cache[f"ck{i}"])
        q, k, v = qkv(layer, a, raw_k, pos, glob, cfg)
        if glob:
            new[f"pk{i}"] = k[..., cfg.head_dim // 2:]
            k = delayed_half(k, cache[f"pk{i}"])
        slots = cache[f"k{i}"].shape[1]
        slot = pos % slots
        keys = cache[f"k{i}"].at[:, slot].set(k)
        values = cache[f"v{i}"].at[:, slot].set(v)
        new[f"k{i}"], new[f"v{i}"] = keys, values
        if jax.default_backend() == "gpu":
            y = causal_attention(q[:, None], keys, values, pos, slots)[:, 0]
        else:
            y = attended(q[:, None], keys, values, (jnp.arange(slots) <= pos)[None])[:, 0]
        extra = links.evaluate(values, matrix(a, layer["link_gate"])[:, None], features[-1][:, None], pos, slots)[:, 0]
        out, new[f"ca{i}"] = conv_step(attention_output(layer, a, y, v, extra), layer["conv_attn"], cache[f"ca{i}"])
        u = out if u is None else u + out
        out, new[f"cm{i}"] = conv_step(mlp(layer, mlp_inputs(layer, done, u, cfg), tokens, grams, cfg), layer["conv_mlp"],
                                       cache[f"cm{i}"])
        u = u + out
        if i % 2:
            done, u = done + [u], None
    new["pos"] = pos + 1
    new["tokens"] = history
    h, new["style"] = p["style"].one(finish(p, depth_mix(done, p["final_depth"])), tokens, cache["previous"], cache["style"])
    logits = vocabulary(p, h, features)
    logits, new["ptr_prev"], new["ptr_keys"] = p["pointer"].one(
        h, history, pos, cache["ptr_prev"], cache["ptr_keys"], logits,cfg.pattern_gain,cfg.pattern_keep)
    return logits, new


def weights(model, mesh):
    # Replication lets each rank evaluate complete, independent rows.
    def put(x):
        return jax.device_put(x, NamedSharding(mesh, P())).astype(F16)
    b = model.stacked_blocks.stacked
    e = b.mlp.expert_mlp
    layers = {
        "attn_norm": b.rms_attn.weight, "attn_down": b.attn_gated_norm.w_down, "attn_up": b.attn_gated_norm.w_up,
        "wq": b.attn.w_q, "wk": b.attn.w_k, "wv": b.attn.w_v, "wo": b.attn.w_o, "attn_gate": b.attn.attn_gate,
        "gain": b.attn.qk_gain, "link_gate": b.attn.link_gate,
        "conv_k": b.attn.sconv_k.weight, "conv_attn": b.sconv_attn.weight, "conv_mlp": b.sconv_mlp.weight,
        "mlp_norm": b.rms_mlp.weight, "mlp_down": b.mlp_gated_norm.w_down, "mlp_up": b.mlp_gated_norm.w_up,
        "router": b.mlp.router, "bias": b.mlp.router_bias, "latent_down": b.mlp.w_latent_down,
        "latent_up": b.mlp.w_latent_up, "latent_norm": b.mlp.latent_norm.weight, "w_down": e.w_down,
        "token_value": model.layer_token_embed,
    }
    if b.gram_scale is not None:
        layers["gram_scale"] = b.gram_scale
    layers = jax.tree.map(put, layers)
    layers.update(
        depth_attn=put(b.depth_q_attn)[..., None], depth_mlp=put(b.depth_q_mlp)[..., None],
        w_gate_up=jnp.concatenate((put(e.w_gate), put(e.w_up)), -1),
        shared_gate_up=jnp.concatenate([put(m.w_gate) for m in b.shared] + [put(m.w_up) for m in b.shared], -1),
        shared_down=jnp.concatenate([put(m.w_down) for m in b.shared], -2),
    )
    return {
        "style": jax.tree.map(put, model.style),
        "pointer": jax.tree.map(put, model.pointer), "copy_head": jax.tree.map(put, model.copy_head),
        "layers": layers, "embed": put(model.token_embed),
        "ngram": put(model.ngram_token_embed), "ngram_proj": put(model.ngram_proj), "recurrence_proj": put(model.recurrence_proj),
        "embed_norm": put(model.embed_norm.weight),
        "embed_down": put(model.embed_gated_norm.w_down), "embed_up": put(model.embed_gated_norm.w_up),
        "final_depth": put(model.final_depth_q)[..., None], "out_norm": put(model.final_norm.weight),
        "out_down": put(model.final_gated_norm.w_down), "out_up": put(model.final_gated_norm.w_up),
        "head": put(model.output_proj),
    }


class Inference:
    def __init__(self, params, cfg, devices):
        self.mesh = Mesh(np.array(devices), ("rows",))
        self.row_shard = NamedSharding(self.mesh, P("rows"))
        self.cfg = cfg
        with jax.set_mesh(self.mesh):
            self.p = weights(params, self.mesh)
            self.decode_weights = self.p
            if len(devices) == 1:
                # Separate per-layer arrays: an incremental step must not copy slices of the stacked experts.
                layers = jax.jit(lambda arrays: tuple(
                    jax.tree.map(lambda a: a[i], arrays) for i in range(cfg.num_layers)
                ))(self.p["layers"])
                self.decode_weights = dict(self.p, layers=layers)
        self.full = jax.jit(jax.shard_map(functools.partial(prefill, cfg=cfg), mesh=self.mesh,
                                          in_specs=(P(), P("rows")), out_specs=P("rows"), check_vma=False))
        self.one = None

    def init_cache(self, batch, max_len):
        cfg = self.cfg

        def zeros(shape, dtype=F16):
            return jax.device_put(np.zeros(shape, dtype=dtype), self.row_shard)

        c = {
            "pos": jax.device_put(np.int32(0), NamedSharding(self.mesh, P())),
            "previous": jax.device_put(np.full(batch, lexical.VOCAB, np.int32), self.row_shard),
            "older": jax.device_put(np.full(batch, lexical.VOCAB, np.int32), self.row_shard),
        }
        c["tokens"] = zeros((batch, max_len), jnp.uint16)
        c["ptr_keys"] = zeros((batch, max_len, pointer.KEY_WIDTH), jnp.float16)
        c["style"] = zeros((batch, style.HEADS, style.VALUE + 1), jnp.float32)
        c["ptr_prev"] = zeros((batch, pointer.RANK), jnp.float16)
        for i in range(cfg.num_layers):
            glob = is_global(i, cfg)
            n = cfg.global_kv_heads if glob else cfg.local_kv_heads
            slots = max_len if glob else min(cfg.sliding_window, max_len)
            for prefix in ("k", "v"):
                c[f"{prefix}{i}"] = zeros((batch, slots, n, cfg.head_dim))
            if glob:
                c[f"pk{i}"] = zeros((batch, n, cfg.head_dim // 2))
            for prefix, width in (("ck", cfg.stored_kv_heads * cfg.head_dim), ("ca", cfg.hidden_dim),
                                  ("cm", cfg.hidden_dim)):
                c[f"{prefix}{i}"] = zeros((batch, cfg.sconv_kernel - 1, width))
        return c

    def decode(self, cache, tokens):
        if self.one is None:
            spec = {name: P() if name == "pos" else P("rows") for name in cache}
            local_step = jax.shard_map(
                functools.partial(step, cfg=self.cfg), mesh=self.mesh,
                in_specs=(P(), spec, P("rows")), out_specs=(P("rows"), spec), check_vma=False,
            )
            self.one = jax.jit(local_step, donate_argnums=(1,))
        return self.one(self.decode_weights, cache, jax.device_put(jnp.asarray(tokens, dtype=jnp.int32), self.row_shard))
