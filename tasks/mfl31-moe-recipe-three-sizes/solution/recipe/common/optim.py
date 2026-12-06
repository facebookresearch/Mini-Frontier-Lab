"""Transparent, zero-recompile dynamic MuonH / AdamH / Adam optimizer."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from levanter.utils.jax_utils import leaf_key_paths
from . import polar

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon
from experiments.grug.fast_track.optimizer import (
    _is_gate_or_router_weight,
    _match_named_sharding_to_params,
    _pin_sharding,
    _scale_invariant_hyperball_updates,
)


@dataclass(frozen=True)
class ScheduleHyperparams:
    peak_muon_lr: float
    peak_adam_lr: float
    beta1: float
    beta2: float
    epsilon: float
    gate_router_wd: float = 0.02
    warmup_frac: float = 0.015
    min_lr_ratio: float = 0.0


def compute_schedule_hyperparams(
    *,
    expected_steps: int,
    batch_size: int,
    hidden_dim: int,
    seq_len: int = 4096,
    lr_mult: float = 1.0,
    min_lr_ratio: float = 0.0,
) -> ScheduleHyperparams:
    tpb = batch_size * seq_len
    tokens = float(max(1, expected_steps) * tpb)
    adam_lr = min(0.05, 0.087571 * (tokens ** -0.3461) * (hidden_dim ** -0.3448) * math.sqrt(tpb)) * lr_mult
    muon_lr = min(0.05, (13.0 / 3.0) * adam_lr)
    eps = 9.676e-18 * math.sqrt(tokens / tpb)
    beta2 = max(0.95, min(0.9999, 0.999 ** (tpb / 131_072)))
    return ScheduleHyperparams(
        peak_muon_lr=muon_lr,
        peak_adam_lr=adam_lr,
        beta1=0.90,
        beta2=beta2,
        epsilon=eps,
        min_lr_ratio=min_lr_ratio,
    )


def eval_step_lrs(hp: ScheduleHyperparams, progress_frac: float) -> tuple[float, float, float]:
    p = min(1.0, max(0.0, progress_frac))
    w = hp.warmup_frac
    if p < w:
        mult = p / max(w, 1e-6)
    else:
        decay_p = (p - w) / max(1.0 - w, 1e-6)
        mult = hp.min_lr_ratio + (1.0 - hp.min_lr_ratio) * ((1.0 - decay_p) ** 1.20)
    wd = hp.gate_router_wd * max(0.0, 1.0 - p)
    return hp.peak_muon_lr * mult, hp.peak_adam_lr * mult, wd


def _classify_leaves(params):
    paths = leaf_key_paths(params)

    def classify(param, path):
        pstr = (".".join(path) if isinstance(path, (list, tuple)) else str(path)).lower()
        if "gram_scale" in pstr:
            return "adam"
        if "depth_q" in pstr or "link_gate" in pstr or "recurrence_proj" in pstr:
            return "adam_wd"
        if "value_bank" in pstr or "mem_code" in pstr or "qk_gain" in pstr or "feature_weight" in pstr:
            return "adam"
        if "lexical_table" in pstr or "token_embed" in pstr or "router_bias" in pstr or _is_gate_or_router_weight(pstr):
            return "adam_wd" if _is_gate_or_router_weight(pstr) else "adam"
        if "output_proj" in pstr or "lm_head" in pstr:
            return "adamh"
        if "gated_norm" in pstr:
            return "muonh"
        if pstr.endswith(".weight"):
            return "adam"
        if hasattr(param, "ndim") and param.ndim in (2, 3, 4):
            return "muonh"
        return "adam"

    return jax.tree.map(classify, params, paths)


class DynamicOptState(NamedTuple):
    count: jax.Array
    muon_state: object
    adam_mu: object
    adam_nu: object


_MUON_DIR = _grug_scale_with_muon(
    momentum=0.95, nesterov=True, steps=5, muon_eps=1e-8, coefficient_type="quintic"
)


def init_optimizer_state(params) -> DynamicOptState:
    labels = _classify_leaves(params)
    muon_params = jax.tree.map(lambda p, lbl: p if lbl == "muonh" else None, params, labels)
    adam_params = jax.tree.map(lambda p, lbl: None if lbl == "muonh" else p, params, labels)
    is_none = lambda x: x is None
    zeros_adam = jax.tree.map(lambda x: None if x is None else jnp.zeros_like(x), adam_params, is_leaf=is_none)
    return DynamicOptState(
        count=jax.sharding.reshard(jnp.zeros([], jnp.int32), jax.sharding.PartitionSpec()),
        muon_state=polar.init(muon_params),
        adam_mu=zeros_adam,
        adam_nu=jax.tree.map(lambda x: None if x is None else jnp.zeros_like(x), adam_params, is_leaf=is_none),
    )


def _adamh_2d_step(p, u, lr):
    p_norm = jnp.sqrt(jnp.sum(jnp.square(p.astype(jnp.float32))))
    u_norm = jnp.sqrt(jnp.sum(jnp.square(u.astype(jnp.float32))))
    new_p = p - lr * u * p_norm / jnp.maximum(u_norm, 1e-10)
    new_p = _pin_sharding(new_p, p)
    new_p_norm = jnp.sqrt(jnp.sum(jnp.square(new_p.astype(jnp.float32))))
    return new_p / jnp.maximum(new_p_norm, 1e-10) * p_norm - p


def optimizer_step(
    grads,
    state: DynamicOptState,
    params,
    *,
    muon_lr: jax.Array,
    adam_lr: jax.Array,
    wd: jax.Array,
    beta1: float = 0.90,
    beta2: jax.Array,
    eps: jax.Array,
):
    labels = _classify_leaves(params)
    is_none = lambda x: x is None

    # 1. MuonH leaves
    muon_grads = jax.tree.map(lambda g, lbl: g if lbl == "muonh" else None, grads, labels)
    muon_params = jax.tree.map(lambda p, lbl: p if lbl == "muonh" else None, params, labels)
    muon_dirs, next_muon_state = polar.directions(muon_grads, state.muon_state, muon_params)
    muon_updates = polar.update_on_sphere(muon_params, muon_dirs, muon_lr)
    muon_updates = _match_named_sharding_to_params(muon_updates, muon_params)

    # 2. AdamH + Adam leaves
    adam_grads = jax.tree.map(lambda g, lbl: None if lbl == "muonh" else g, grads, labels)
    count_inc = state.count + jnp.array(1, dtype=jnp.int32)
    b1_t = jnp.asarray(beta1, jnp.float32)
    b2_t = beta2.astype(jnp.float32)
    bc1 = 1.0 - jnp.power(b1_t, count_inc.astype(jnp.float32))
    bc2 = 1.0 - jnp.power(b2_t, count_inc.astype(jnp.float32))

    next_mu = jax.tree.map(
        lambda m, g: None if g is None else b1_t * m + (1.0 - b1_t) * g.astype(m.dtype),
        state.adam_mu, adam_grads, is_leaf=is_none,
    )
    next_nu = jax.tree.map(
        lambda v, g: None if g is None else b2_t * v + (1.0 - b2_t) * jnp.square(g.astype(v.dtype)),
        state.adam_nu, adam_grads, is_leaf=is_none,
    )

    def combine_update(p, mu_u, m, v, lbl):
        if p is None:
            return None
        if lbl == "muonh":
            return mu_u
        u = (m / bc1) / (jnp.sqrt(v / bc2) + eps)
        if lbl == "adamh":
            return _adamh_2d_step(p, u, muon_lr)
        if lbl == "adam_wd":
            u = u + wd * p
        return -adam_lr * u

    updates = jax.tree.map(combine_update, params, muon_updates, next_mu, next_nu, labels, is_leaf=is_none)
    return updates, DynamicOptState(
        count=count_inc,
        muon_state=next_muon_state,
        adam_mu=next_mu,
        adam_nu=next_nu,
    )
