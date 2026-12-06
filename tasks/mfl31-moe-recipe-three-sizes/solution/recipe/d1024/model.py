"""High-throughput dropless LatentMoE Transformer on 8xH100 (SM90 QuACK + Block AttnRes + PKO)."""
from __future__ import annotations

from dataclasses import dataclass
import math

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from haliax.jax_utils import tree_checkpoint_name
from haliax.nn import ArrayStacked
from jax import random, shard_map
from jax.sharding import PartitionSpec as P, get_abstract_mesh, reshard
from levanter.grug.attention import AttentionMask, align_kv_heads, attention, fa4_cute_segment_bounds
from levanter.grug.sharding import unshard
from levanter.kernels.pallas.short_conv import short_conv

from ..common import lexical, lexical_small, links
from . import grouproute
from ..common.copying import CopyHead
from .pointer import Pointer
from .style import Style
from .quack_sm90 import interleave_gate_up_sharded, run_local_moe

_BATCH_AXES = ("replica_dcn", "data", "expert")
_FSDP_AXES = ("data", "expert")
_GATED_NORM_RANK = 128
_ROUTING_RENORM_SUM = 2.5
_QB_BINS = 1024
_QB_SUBSAMPLE = 16
# Rows per hash bank and channels per row of the n-gram embedding at each residual width.
NGRAM_TABLE = {512: (131072, 24), 768: (262144, 32), 1024: (524288, 96)}


@jax.custom_vjp
def _take_rows(table: jax.Array, ids: jax.Array) -> jax.Array:
    return table[ids]


def _take_rows_fwd(table, ids):
    return table[ids], (table, ids)


def _take_rows_bwd(residual, cotangent):
    # A frequent ID occurs thousands of times per batch, and XLA's 16-bit scatter-add crawls on repeated
    # indices. Summing the cotangents in FP32 is two orders of magnitude faster and does not swamp small terms.
    table, ids = residual
    updates = cotangent.reshape(-1, cotangent.shape[-1]).astype(jnp.float32)
    total = jax.ops.segment_sum(updates, ids.reshape(-1), num_segments=table.shape[0])
    return total.astype(table.dtype), None


_take_rows.defvjp(_take_rows_fwd, _take_rows_bwd)


def _row_gather(table: jax.Array, ids: jax.Array) -> jax.Array:
    """Gather rows of a replicated table for batch-sharded integer IDs of any rank."""
    spec = P(_BATCH_AXES, *([None] * (ids.ndim - 1)))
    return shard_map(
        _take_rows,
        mesh=get_abstract_mesh(),
        in_specs=(P(None, None), spec),
        out_specs=P(_BATCH_AXES, *([None] * ids.ndim)),
        check_vma=False,
    )(table, reshard(ids, spec))


@dataclass(frozen=True)
class RecipeModelConfig:
    vocab_size: int
    hidden_dim: int
    num_layers: int
    num_heads: int
    local_kv_heads: int
    global_kv_heads: int
    head_dim: int
    latent_dim: int
    intermediate_dim: int
    shared_intermediate_dim: int
    private_dim: int = 0
    num_shared_experts: int = 2
    num_experts: int = 384
    num_experts_per_token: int = 8
    extra_vote_weight: float = 1.0
    extra_group_mode: int = 0
    pattern_gain: float = 0.0
    pattern_keep: float = 1.0
    max_seq_len: int = 4096
    sliding_window: int = 2048
    global_every: int = 4
    qk_mult: float = 1.3
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    sconv_kernel: int = 4
    embed_init_std: float | None = None
    use_pko: bool = True
    use_block_attn_res: bool = True
    remat_mode: str = "none"

    @property
    def projected_dim(self):
        return self.latent_dim + 7 * self.private_dim

    @property
    def initializer_std(self) -> float:
        return 0.5 / math.sqrt(self.hidden_dim)

    @property
    def stored_kv_heads(self) -> int:
        return max(self.local_kv_heads, self.global_kv_heads)


def _init_weight(key, shape, std: float) -> jax.Array:
    return std * random.truncated_normal(key, -3, 3, shape)


def rms_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    return (x * jax.lax.rsqrt(var + eps)).astype(x.dtype)


def _depth_mix_seq(blocks: tuple[jax.Array, ...], u: jax.Array | None, q_vec: jax.Array) -> jax.Array:
    """K-scaled softmax depth attention over completed 2-block groups + intra-group partial u."""
    cands = blocks if u is None else (*blocks, u)
    if len(cands) == 1:
        return cands[0]
    if jax.default_backend()=="gpu":
        from .depth import mix
        return mix(cands,q_vec,_BATCH_AXES)
    stack = jnp.stack(cands, axis=0)  # [K, B, S, D]
    sf = stack.astype(jnp.float32)
    normed = (sf * jax.lax.rsqrt(jnp.mean(jnp.square(sf), axis=-1, keepdims=True) + 1e-6)).astype(stack.dtype)
    q_rep = reshard(q_vec, P(None))
    if jax.default_backend() == "cpu":
        scores = jnp.einsum("kbsd,d->kbs", normed.astype(jnp.float32), q_rep.astype(jnp.float32))
    else:
        scores = jnp.einsum("kbsd,d->kbs", normed, q_rep.astype(normed.dtype), preferred_element_type=jnp.float32)
    scores = scores * (1.0 / math.sqrt(q_vec.shape[0]))
    alpha = (float(len(cands)) * jax.nn.softmax(scores, axis=0)).astype(stack.dtype)
    out = jnp.einsum("kbs,kbsd->bsd", alpha, stack)
    return reshard(out, P(_BATCH_AXES, None, None))


class RMSNorm(eqx.Module):
    weight: jax.Array
    eps: float = eqx.field(static=True)

    @staticmethod
    def init(dim: int, eps: float) -> "RMSNorm":
        return RMSNorm(weight=jnp.ones((dim,), dtype=jnp.float32), eps=eps)

    def __call__(self, x: jax.Array) -> jax.Array:
        w = unshard(self.weight)
        xf = x.astype(jnp.float32)
        return (xf * jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + self.eps) * w).astype(x.dtype)


class GatedNorm(eqx.Module):
    w_down: jax.Array
    w_up: jax.Array

    @staticmethod
    def init(hidden_dim: int, std: float, *, key) -> "GatedNorm":
        kd, ku = random.split(key)
        return GatedNorm(
            w_down=reshard(_init_weight(kd, (hidden_dim, _GATED_NORM_RANK), std), P(_FSDP_AXES, None)),
            w_up=reshard(_init_weight(ku, (_GATED_NORM_RANK, hidden_dim), std), P(None, _FSDP_AXES)),
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        wd = reshard(self.w_down, P(None, None))
        wu = reshard(self.w_up, P(None, None))
        g = jax.nn.silu(jnp.einsum("...d,dr->...r", x, wd))
        return x * jax.nn.sigmoid(jnp.einsum("...r,rd->...d", g, wu)).astype(x.dtype)


class ShortConv(eqx.Module):
    weight: jax.Array
    kernel_size: int = eqx.field(static=True)

    @staticmethod
    def init(channels: int, kernel_size: int) -> "ShortConv":
        w = jnp.zeros((kernel_size, channels)).at[0].set(1.0)
        return ShortConv(weight=reshard(w, P(None, _FSDP_AXES)), kernel_size=kernel_size)

    def __call__(self, x: jax.Array, segment_ids: jax.Array | None) -> jax.Array:
        return short_conv(reshard(self.weight, P(None, None)), x, segment_ids, batch_axes=_BATCH_AXES)


class CausalSelfAttention(eqx.Module):
    w_q: jax.Array
    w_k: jax.Array
    w_v: jax.Array
    w_o: jax.Array
    attn_gate: jax.Array
    link_gate: jax.Array
    qk_gain: jax.Array
    sconv_k: ShortConv
    cfg: RecipeModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: RecipeModelConfig, *, key) -> "CausalSelfAttention":
        kq, kk, kv, ko = random.split(key, 4)
        d, n, m, h, std = cfg.hidden_dim, cfg.num_heads, cfg.stored_kv_heads, cfg.head_dim, cfg.initializer_std
        return CausalSelfAttention(
            w_q=reshard(_init_weight(kq, (d, n * h), std), P(_FSDP_AXES, "model")),
            w_k=reshard(_init_weight(kk, (d, m * h), std), P(_FSDP_AXES, "model")),
            w_v=reshard(_init_weight(kv, (d, m * h), std), P(_FSDP_AXES, "model")),
            w_o=reshard(_init_weight(ko, (n * h, d), std), P("model", _FSDP_AXES)),
            attn_gate=reshard(jnp.zeros((d, n)), P(_FSDP_AXES, None)),
            link_gate=reshard(jnp.zeros((d, n * links.TAPS)), P(_FSDP_AXES, None)),
            qk_gain=reshard(jnp.full((n,), cfg.qk_mult, dtype=jnp.float32), P(None)),
            sconv_k=ShortConv.init(m * h, cfg.sconv_kernel),
            cfg=cfg,
        )

    def __call__(
        self,
        x: jax.Array,
        mask: AttentionMask,
        is_global: bool,
        cos: jax.Array,
        sin: jax.Array,
        is_doc_start: jax.Array,
        link_ids: jax.Array,
    ) -> jax.Array:
        cfg = self.cfg
        hd = cfg.head_dim
        half = hd // 2

        if cfg.hidden_dim == 1024:
            # Five disjoint projections of the same tokens. Concatenate before
            # the weight all-gather; pad only the last (unused) output columns.
            matrices = (self.w_q, self.w_k, self.w_v, self.attn_gate, self.link_gate)
            rhs = jnp.concatenate([reshard(z, P(_FSDP_AXES, None)) for z in matrices], axis=1)
            rhs = jnp.pad(rhs, ((0, 0), (0, (-rhs.shape[-1]) % 128)))
            bundle = jnp.einsum("bsh,hd->bsd", x, reshard(rhs, P(None,None)),
                                out_sharding=P(_BATCH_AXES,None,None))
            width = cfg.num_heads * hd
            kv = cfg.stored_kv_heads * hd
            gates = width + 2*kv
            q = rearrange(bundle[..., :width], "... (n d) -> ... n d", d=hd)
            k_flat = bundle[..., width:width+kv]
            v = rearrange(bundle[..., width+kv:gates], "... (m d) -> ... m d", d=hd)
            gate_raw = bundle[..., gates:gates+cfg.num_heads]
            link_raw = bundle[..., gates+cfg.num_heads:gates+cfg.num_heads*(1+links.TAPS)]
        else:
            q = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_q), "... (n d) -> ... n d", d=hd)
            k_flat = jnp.einsum("bsh,hd->bsd", x, self.w_k)
            v = rearrange(jnp.einsum("bsh,hd->bsd", x, self.w_v), "... (m d) -> ... m d", d=hd)

        seg = mask.segment_ids[0] if mask.segment_ids is not None else None
        k_flat = self.sconv_k(k_flat, seg)
        k = rearrange(k_flat, "... (m d) -> ... m d", d=hd)

        n_kv = cfg.global_kv_heads if is_global else cfg.local_kv_heads
        kv_spec = P(_BATCH_AXES, None, None, None)
        k = reshard(k, kv_spec)
        v = reshard(v, kv_spec)
        if n_kv != cfg.stored_kv_heads:
            k = align_kv_heads(k[:, :, :n_kv, :], num_q_heads=cfg.stored_kv_heads)
            v = align_kv_heads(v[:, :, :n_kv, :], num_q_heads=cfg.stored_kv_heads)

        def _rope_first_half(t_in):
            x1, x2 = jnp.split(t_in[..., :half], 2, axis=-1)
            xr = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(t_in.dtype)
            return jnp.concatenate([xr, t_in[..., half:]], axis=-1)

        if is_global and cfg.use_pko:
            q = _rope_first_half(jnp.concatenate([rms_norm(q[..., :half]), rms_norm(q[..., half:])], axis=-1))
            kn = _rope_first_half(jnp.concatenate([rms_norm(k[..., :half]), rms_norm(k[..., half:])], axis=-1))
            k2 = kn[..., half:]
            k2_shift = jnp.concatenate([jnp.zeros_like(k2[:, :1]), k2[:, :-1]], axis=1)
            k2_shift = jnp.where(is_doc_start[:, :, None, None], jnp.zeros_like(k2_shift), k2_shift)
            k = jnp.concatenate([kn[..., :half], k2_shift], axis=-1)
        else:
            q, k = rms_norm(q), rms_norm(k)
            if not is_global:
                q, k = _rope_first_half(q), _rope_first_half(k)

        gain = reshard(self.qk_gain, P(None)).astype(q.dtype)[None, None, :, None]
        q = reshard(q * gain, kv_spec)
        attn_impl = "gpu_fa4_cute" if jax.default_backend() == "gpu" else None
        if attn_impl is not None and cfg.hidden_dim==1024:
            from ..common.hopper import attention as hopper_attention
            attn_out = hopper_attention(q,k,v,mask)
        else:
            attn_out = attention(q, k, v, mask, implementation=attn_impl)
        attn_out = tree_checkpoint_name(attn_out, "attn_out")

        aligned_v = reshard(align_kv_heads(v, num_q_heads=attn_out.shape[2]), kv_spec)
        dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
        v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
        attn_out = attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v

        read_gate = link_raw if cfg.hidden_dim == 1024 else jnp.einsum("bsd,dn->bsn", x, reshard(self.link_gate, P(None, None)))
        attn_out = attn_out + links.train_read(v, read_gate, link_ids, cfg.max_seq_len if is_global else cfg.sliding_window)

        raw = gate_raw if cfg.hidden_dim == 1024 else jnp.einsum("bsd,dn->bsn", x, reshard(self.attn_gate, P(None, None)))
        gate = 2 * jax.nn.sigmoid(raw)[..., None]
        attn_out = (gate * attn_out).reshape(*attn_out.shape[:-2], attn_out.shape[-2] * attn_out.shape[-1])
        return jnp.einsum("bsh,hd->bsd", attn_out, self.w_o, out_sharding=P(_BATCH_AXES))


class ExpertMlp(eqx.Module):
    w_gate: jax.Array
    w_up: jax.Array
    w_down: jax.Array

    @staticmethod
    def init(num_experts: int, hidden_dim: int, inter_dim: int, std: float, *, key) -> "ExpertMlp":
        kg, ku, kd = random.split(key, 3)
        return ExpertMlp(
            w_gate=reshard(_init_weight(kg, (num_experts, hidden_dim, inter_dim), std), P(_FSDP_AXES,None,None)),
            w_up=reshard(_init_weight(ku, (num_experts, hidden_dim, inter_dim), std), P(_FSDP_AXES,None,None)),
            w_down=reshard(_init_weight(kd, (num_experts, inter_dim, hidden_dim), std), P(_FSDP_AXES,None,None)),
        )


class MoEMLP(eqx.Module):
    router: jax.Array
    router_bias: jax.Array
    expert_mlp: ExpertMlp
    w_latent_down: jax.Array
    latent_norm: RMSNorm
    w_latent_up: jax.Array
    cfg: RecipeModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: RecipeModelConfig, *, key) -> "MoEMLP":
        kr, ke, kd, ku = random.split(key, 4)
        d, lat, inter, e, std = cfg.hidden_dim, cfg.latent_dim, cfg.intermediate_dim, cfg.num_experts, cfg.initializer_std
        return MoEMLP(
            router=reshard(_init_weight(kr, (d, e), std), P(_FSDP_AXES, None)),
            router_bias=jnp.zeros((e,)),
            expert_mlp=ExpertMlp.init(e, lat, inter, std, key=ke),
            w_latent_down=reshard(_init_weight(kd, (d, cfg.projected_dim), std), P(_FSDP_AXES, "model")),
            latent_norm=RMSNorm.init(cfg.projected_dim, cfg.layer_norm_eps),
            w_latent_up=reshard(_init_weight(ku, (cfg.projected_dim, d), std * math.sqrt(lat / cfg.projected_dim)), P("model", _FSDP_AXES)),
            cfg=cfg,
        )

    def __call__(
        self,
        x: jax.Array,
        qb_lo: jax.Array | None = None,
        qb_hi: jax.Array | None = None,
        *,
        collect_qb: bool = True,
    ):
        cfg = self.cfg
        b, s, _ = x.shape
        x_flat = reshard(rearrange(x, "b s d -> (b s) d"), P(_BATCH_AXES, None))
        r_w = reshard(self.router, P(None, None))
        if jax.default_backend() == "cpu":
            router_logits = jnp.einsum("td,de->te", x_flat.astype(jnp.float32), r_w.astype(jnp.float32))
        else:
            router_logits = jnp.einsum("td,de->te", x_flat, r_w, preferred_element_type=jnp.float32)
        biased_logits = router_logits + jax.lax.stop_gradient(self.router_bias)
        grouped=cfg.hidden_dim==1024
        if grouped:
            if collect_qb and jax.default_backend()=="gpu":
                from .groupselect import training as select_group_winners
                selected_experts,group_alpha=select_group_winners(router_logits, self.router_bias)
            else:
                selected_experts,group_alpha=grouproute.choose(biased_logits,cfg.num_experts_per_token)
        else:
            topk_logits, selected_experts = jax.lax.top_k(biased_logits, cfg.num_experts_per_token + 1)
            qb_alpha = topk_logits[:, -1:]
            selected_experts = selected_experts[:, :-1].astype(jnp.int32)
        unbiased_topk = jnp.take_along_axis(router_logits, selected_experts, axis=-1)
        if grouped and collect_qb and jax.default_backend()=="gpu":
            from .routegrad import selected
            unbiased_topk=selected(x_flat,r_w,selected_experts,unbiased_topk)
        cw_f = jax.nn.sigmoid(unbiased_topk)
        cw = (cw_f * (_ROUTING_RENORM_SUM / (jnp.sum(cw_f, axis=-1, keepdims=True) + 1e-9))).astype(x.dtype)

        routed_in = jnp.einsum(
            "td,dl->tl", x_flat, self.w_latent_down.astype(x_flat.dtype), out_sharding=P(_BATCH_AXES, None)
        )
        routed_in = self.latent_norm(routed_in)

        mesh = get_abstract_mesh()
        E = cfg.num_experts
        wg = reshard(self.expert_mlp.w_gate, P(_FSDP_AXES,None,None))
        wu = reshard(self.expert_mlp.w_up, P(_FSDP_AXES,None,None))
        w13_sharded = shard_map(
            interleave_gate_up_sharded,
            mesh=mesh,
            in_specs=(P(_FSDP_AXES,None,None), P(_FSDP_AXES,None,None)),
            out_specs=P(_FSDP_AXES,None,None),
            check_vma=False,
        )(wg, wu)
        ep=grouped and mesh.shape["data"]==8 and collect_qb
        ws=P(_FSDP_AXES,None,None) if ep else P(None,None,None)
        w13_rep=reshard(w13_sharded,ws)
        w2_rep=reshard(self.expert_mlp.w_down,ws)

        if collect_qb:
            assert qb_lo is not None and qb_hi is not None
            if grouped:
                distance=(router_logits.reshape(-1,8,E//8)-group_alpha).reshape(router_logits.shape)
            else:
                distance=router_logits-qb_alpha
            s_ma=reshard(jax.lax.stop_gradient(distance),P(_BATCH_AXES,None))

            def _local_train(s_loc, xl, sel_l, cw_l, w13_r, w2_r, lo_s, hi_s):
                s_sub = s_loc[::_QB_SUBSAMPLE]
                lo_obs = jnp.min(s_sub)[None]
                hi_obs = jnp.max(s_sub)[None]
                bw = (hi_s - lo_s) / _QB_BINS
                e_ids = jnp.arange(E, dtype=jnp.int32)[None, :]
                idx = jnp.clip(((s_sub - lo_s) / bw).astype(jnp.int32), 0, _QB_BINS - 1)
                counts_loc = jnp.bincount((e_ids * _QB_BINS + idx).reshape(-1), length=E * _QB_BINS).reshape(
                    1, E, _QB_BINS
                )
                if ep:
                    out_l=grouproute.dispatch(xl,sel_l,cw_l,w13_r,w2_r,experts=E, private=cfg.private_dim)
                elif cfg.private_dim:
                    out_l = grouproute.unpartitioned(xl,sel_l,cw_l,w13_r,w2_r,E,cfg.private_dim)
                else:
                    out_l = run_local_moe(xl, sel_l, cw_l, w13_r, w2_r, num_experts=E,compressed=cfg.hidden_dim==1024)
                return out_l, counts_loc, lo_obs, hi_obs

            routed_flat, counts_loc, lo_obs, hi_obs = shard_map(
                _local_train,
                mesh=mesh,
                in_specs=(
                    P(_BATCH_AXES, None),
                    P(_BATCH_AXES, None),
                    P(_BATCH_AXES, None),
                    P(_BATCH_AXES, None),
                    ws,
                    ws,
                    P(),
                    P(),
                ),
                out_specs=(P(_BATCH_AXES, None), P(_BATCH_AXES, None, None), P(_BATCH_AXES), P(_BATCH_AXES)),
                check_vma=False,
            )(s_ma, routed_in, selected_experts, cw, w13_rep, w2_rep, reshard(qb_lo, P()), reshard(qb_hi, P()))
            qb_out = (counts_loc, lo_obs, hi_obs)
        else:
            routed_flat = shard_map(
                lambda xl, sel_l, cw_l, w13_r, w2_r: (grouproute.unpartitioned(xl,sel_l,cw_l,w13_r,w2_r,E,cfg.private_dim) if cfg.private_dim else run_local_moe(xl, sel_l, cw_l, w13_r, w2_r, num_experts=E,compressed=cfg.hidden_dim==1024)),
                mesh=mesh,
                in_specs=(
                    P(_BATCH_AXES, None),
                    P(_BATCH_AXES, None),
                    P(_BATCH_AXES, None),
                    P(None, None, None),
                    P(None, None, None),
                ),
                out_specs=P(_BATCH_AXES, None),
                check_vma=False,
            )(routed_in, selected_experts, cw, w13_rep, w2_rep)
            qb_out = None

        routed_flat = jnp.einsum(
            "tl,ld->td", routed_flat, self.w_latent_up.astype(routed_flat.dtype), out_sharding=P(_BATCH_AXES, None)
        )
        routed = reshard(rearrange(routed_flat, "(b s) d -> b s d", b=b, s=s), P(_BATCH_AXES))
        return routed, qb_out


class DenseMLP(eqx.Module):
    w_gate: jax.Array
    w_up: jax.Array
    w_down: jax.Array

    @staticmethod
    def init(d: int, inter: int, std: float, *, key) -> "DenseMLP":
        kg, ku, kd = random.split(key, 3)
        return DenseMLP(
            w_gate=reshard(_init_weight(kg, (d, inter), std), P(_FSDP_AXES, "model")),
            w_up=reshard(_init_weight(ku, (d, inter), std), P(_FSDP_AXES, "model")),
            w_down=reshard(_init_weight(kd, (inter, d), std), P("model", _FSDP_AXES)),
        )


def _fused_shared_experts(x: jax.Array, shared: tuple[DenseMLP, ...], token_table: jax.Array,
                          token_ids: jax.Array, grams, gram_scale) -> jax.Array:
    b, s, _ = x.shape
    xf = rearrange(x, "b s d -> (b s) d")
    w_gates = [reshard(e.w_gate, P(_FSDP_AXES, None)) for e in shared]
    w_ups = [reshard(e.w_up, P(_FSDP_AXES, None)) for e in shared]
    w_downs = [reshard(e.w_down, P(None, _FSDP_AXES)) for e in shared]
    w_gu = jnp.concatenate([*w_gates, *w_ups], axis=-1)
    w_d = jnp.concatenate(w_downs, axis=0)
    gu = jnp.einsum("td,dm->tm", xf, w_gu)
    g, u = jnp.split(gu, 2, axis=-1)
    # The first value channels receive a layer-specific embedding of the current token.
    value = rearrange(_row_gather(token_table, token_ids), "b s r -> (b s) r").astype(u.dtype)
    rank = value.shape[-1]
    if gram_scale is None:
        u = jnp.concatenate([u[:, :rank] + value, u[:, rank:]], axis=-1)
    else:
        code = grams.reshape(-1, grams.shape[-1]).astype(u.dtype)
        end = rank + code.shape[-1]
        g = jnp.concatenate((g[:, :rank], g[:, rank:end] + code * gram_scale[0], g[:, end:]), axis=-1)
        u = jnp.concatenate((u[:, :rank] + value, u[:, rank:end] + code * gram_scale[1], u[:, end:]), axis=-1)
    out = jnp.einsum("tm,md->td", jax.nn.silu(g) * u, w_d, out_sharding=P(_BATCH_AXES))
    return reshard(rearrange(out, "(b s) d -> b s d", b=b, s=s), P(_BATCH_AXES))


class Block(eqx.Module):
    rms_attn: RMSNorm
    attn_gated_norm: GatedNorm
    attn: CausalSelfAttention
    rms_mlp: RMSNorm
    mlp_gated_norm: GatedNorm
    mlp: MoEMLP
    shared: tuple[DenseMLP, ...]
    sconv_attn: ShortConv
    sconv_mlp: ShortConv
    gram_scale: jax.Array
    depth_q_attn: jax.Array
    depth_q_mlp: jax.Array

    @staticmethod
    def init(cfg: RecipeModelConfig, *, key) -> "Block":
        ka, km, ks, kgna, kgnm = random.split(key, 5)
        d, std = cfg.hidden_dim, cfg.initializer_std
        skeys = (ks,) if cfg.num_shared_experts == 1 else tuple(random.split(ks, cfg.num_shared_experts))
        return Block(
            rms_attn=RMSNorm.init(d, cfg.layer_norm_eps),
            attn_gated_norm=GatedNorm.init(d, std, key=kgna),
            attn=CausalSelfAttention.init(cfg, key=ka),
            rms_mlp=RMSNorm.init(d, cfg.layer_norm_eps),
            mlp_gated_norm=GatedNorm.init(d, std, key=kgnm),
            mlp=MoEMLP.init(cfg, key=km),
            shared=tuple(DenseMLP.init(d, cfg.shared_intermediate_dim, std, key=sk) for sk in skeys),
            sconv_attn=ShortConv.init(d, cfg.sconv_kernel),
            sconv_mlp=ShortConv.init(d, cfg.sconv_kernel),
            gram_scale=reshard(jnp.tile(jnp.array([[1.5],[3.0]], dtype=jnp.float32),
                                       (1, lexical_small.BANKS*NGRAM_TABLE[d][1])), P(None, None)) if d != 1024 else None,
            depth_q_attn=reshard(jnp.zeros((d,), dtype=jnp.float32), P(_FSDP_AXES)),
            depth_q_mlp=reshard(jnp.zeros((d,), dtype=jnp.float32), P(_FSDP_AXES)),
        )

    def __call__(
        self,
        completed_blocks: tuple[jax.Array, ...],
        u: jax.Array | None,
        mask: AttentionMask,
        is_global: bool,
        cos: jax.Array,
        sin: jax.Array,
        is_doc_start: jax.Array,
        token_table: jax.Array,
        gram_value: jax.Array,
        link_ids: jax.Array,
        token_ids: jax.Array,
        qb_lo: jax.Array | None = None,
        qb_hi: jax.Array | None = None,
        *,
        collect_qb: bool = True,
        use_bar: bool = True,
    ):
        seg = mask.segment_ids[0] if mask.segment_ids is not None else None
        if use_bar:
            h_attn = _depth_mix_seq(completed_blocks, u, reshard(self.depth_q_attn, P(None)))
            a_in = self.attn_gated_norm(self.rms_attn(h_attn))
            a_out = self.sconv_attn(self.attn(a_in, mask, is_global, cos, sin, is_doc_start, link_ids), seg)
            u_mid = a_out if u is None else (u + a_out)
            h_mlp = _depth_mix_seq(completed_blocks, u_mid, reshard(self.depth_q_mlp, P(None)))
            m_in = self.mlp_gated_norm(self.rms_mlp(h_mlp))
            m_out, qb_out = self.mlp(m_in, qb_lo, qb_hi, collect_qb=collect_qb)
            if self.shared:
                m_out = m_out + _fused_shared_experts(m_in, self.shared, token_table, token_ids, gram_value, self.gram_scale)
            m_out = self.sconv_mlp(m_out, seg)
            return u_mid + m_out, qb_out

        x = completed_blocks[0]
        a_in = self.attn_gated_norm(self.rms_attn(x))
        a_out = self.sconv_attn(self.attn(a_in, mask, is_global, cos, sin, is_doc_start, link_ids), seg)
        x = x + a_out
        m_in = self.mlp_gated_norm(self.rms_mlp(x))
        m_out, qb_out = self.mlp(m_in, qb_lo, qb_hi, collect_qb=collect_qb)
        if self.shared:
            m_out = m_out + _fused_shared_experts(m_in, self.shared, token_table, token_ids, gram_value, self.gram_scale)
        m_out = self.sconv_mlp(m_out, seg)
        return x + m_out, qb_out


class Transformer(eqx.Module):
    token_embed: jax.Array
    embed_norm: RMSNorm
    embed_gated_norm: GatedNorm
    output_proj: jax.Array
    stacked_blocks: ArrayStacked[Block]
    final_depth_q: jax.Array
    final_norm: RMSNorm
    final_gated_norm: GatedNorm
    ngram_token_embed: jax.Array
    ngram_proj: jax.Array
    recurrence_proj: jax.Array
    layer_token_embed: jax.Array
    copy_head: CopyHead
    style: Style
    pointer: Pointer
    config: RecipeModelConfig = eqx.field(static=True)

    @staticmethod
    def init(cfg: RecipeModelConfig, *, key) -> "Transformer":
        ke, ko, kegn, kfgn, *bkeys = random.split(key, cfg.num_layers + 4)
        kn, kp, kv, kptr = random.split(random.fold_in(key, 7919), 4)
        d, std = cfg.hidden_dim, cfg.initializer_std
        emb_std = cfg.embed_init_std if cfg.embed_init_std is not None else std
        buckets, channel = NGRAM_TABLE[d]
        banks = lexical.BANKS if d == 1024 else lexical_small.BANKS
        fan = banks * channel
        replicate = lambda tree: jax.tree.map(lambda a: reshard(a, P(*([None] * a.ndim))), tree)
        return Transformer(
            ngram_token_embed=reshard(_init_weight(kn, (banks * buckets, channel), std), P(_FSDP_AXES, None)),
            recurrence_proj=reshard(_init_weight(random.fold_in(key, 4637), (32, d), std), P(None, _FSDP_AXES)),
            ngram_proj=reshard(_init_weight(kp, (fan, d), 0.5 / math.sqrt(fan)), P(None, _FSDP_AXES)),
            layer_token_embed=reshard(
                _init_weight(kv, (cfg.num_layers, cfg.vocab_size, d // 2), 0.1), P(None, _FSDP_AXES, None)
            ),
            copy_head=replicate(CopyHead.create(d)),
            pointer=replicate(Pointer.create(d, kptr)),
            style=replicate(Style.init(d,cfg.vocab_size,random.fold_in(key,12719))),
            token_embed=reshard(_init_weight(ke, (cfg.vocab_size, d), emb_std), P(None, None)),
            embed_norm=RMSNorm.init(d, cfg.layer_norm_eps),
            embed_gated_norm=GatedNorm.init(d, std, key=kegn),
            output_proj=reshard(_init_weight(ko, (d, cfg.vocab_size), std), P(_FSDP_AXES, "model")),
            stacked_blocks=ArrayStacked.init(cfg.num_layers, Block)(cfg, key=jnp.stack(bkeys)),
            final_depth_q=reshard(jnp.zeros((d,), dtype=jnp.float32), P(_FSDP_AXES)),
            final_norm=RMSNorm.init(d, cfg.layer_norm_eps),
            final_gated_norm=GatedNorm.init(d, std, key=kfgn),
            config=cfg,
        )

    def _embed_and_metadata(self, token_ids: jax.Array, segment_ids: jax.Array | None, recurrence):
        cfg = self.config
        token_ids = reshard(token_ids, P(_BATCH_AXES, None))
        hidden = _row_gather(self.token_embed, token_ids)
        # Read the causal n-gram banks for the tokens ending at each position.
        lex = lexical if cfg.hidden_dim == 1024 else lexical_small
        gram_ids = lex.row_indices(token_ids, self.ngram_token_embed.shape[0] // lex.BANKS)
        grams = _row_gather(reshard(self.ngram_token_embed, P(None, None)), gram_ids)
        grams = grams.reshape(*token_ids.shape, -1, out_sharding=P(_BATCH_AXES, None, None))
        hidden = hidden + jnp.einsum("bsr,rd->bsd", grams, self.ngram_proj, out_sharding=P(_BATCH_AXES))
        hidden = hidden + .25 * jnp.einsum("bsr,rd->bsd", recurrence.astype(hidden.dtype), self.recurrence_proj, out_sharding=P(_BATCH_AXES))
        hidden = self.embed_gated_norm(self.embed_norm(hidden))

        B, S = hidden.shape[0], hidden.shape[1]
        if segment_ids is not None:
            q_seg = reshard(segment_ids, P(_BATCH_AXES))
            seg_pair = (q_seg, q_seg)
            doc_start = jnp.concatenate(
                [jnp.ones_like(q_seg[:, :1], dtype=jnp.bool_), q_seg[:, 1:] != q_seg[:, :-1]], axis=1
            )
            doc_start = reshard(doc_start, P(_BATCH_AXES))
        else:
            seg_pair = None
            ds_seq = reshard(jnp.zeros((1, S), dtype=jnp.bool_).at[:, 0].set(True), P(None, None))
            doc_start = reshard(jnp.broadcast_to(ds_seq, (B, S)), P(_BATCH_AXES))

        short_mask = AttentionMask(is_causal=True, sliding_window=cfg.sliding_window, segment_ids=seg_pair)
        long_mask = AttentionMask(is_causal=True, sliding_window=None, segment_ids=seg_pair)
        long_lb, valid = fa4_cute_segment_bounds(long_mask, batch_size=B, seq_len=S, sliding_window=None)
        short_lb, _ = fa4_cute_segment_bounds(short_mask, batch_size=B, seq_len=S, sliding_window=cfg.sliding_window)
        long_lb = reshard(long_lb, P(_BATCH_AXES))
        short_lb = reshard(short_lb, P(_BATCH_AXES))
        valid = reshard(valid, P(_BATCH_AXES))

        half_rot = cfg.head_dim // 4
        inv_freq = 1.0 / (cfg.rope_theta ** (jnp.arange(0, half_rot, dtype=jnp.float32) / half_rot))
        angles = jnp.arange(S, dtype=jnp.float32)[:, None] * inv_freq[None, :]
        cos = reshard(jnp.cos(angles)[None, :, None, :], P(None, None, None, None))
        sin = reshard(jnp.sin(angles)[None, :, None, :], P(None, None, None, None))
        return hidden, long_mask, short_mask, long_lb, short_lb, valid, cos, sin, doc_start, grams

    def _run_layers(
        self,
        hidden: jax.Array,
        long_mask: AttentionMask,
        short_mask: AttentionMask,
        gram_value: jax.Array,
        long_lb: jax.Array,
        short_lb: jax.Array,
        valid: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        doc_start: jax.Array,
        link_ids: jax.Array,
        token_ids: jax.Array,
        qb_lo: jax.Array | None,
        qb_hi: jax.Array | None,
        *,
        collect_qb: bool,
    ):
        cfg = self.config
        sb = self.stacked_blocks.stacked
        token_ids = reshard(token_ids, P(_BATCH_AXES, None))
        token_tables = reshard(self.layer_token_embed, P(None, None, None))
        is_gpu = jax.default_backend() == "gpu"
        rmode = cfg.remat_mode if collect_qb else "none"

        def _call_one(l: int, completed_t: tuple[jax.Array, ...], u_in: jax.Array | None):
            blk = jax.tree.map(lambda a: a[l] if eqx.is_array(a) else a, sb)
            is_glob = ((l + 1) % cfg.global_every == 0) or (l == cfg.num_layers - 1)
            if is_gpu:
                lmask = long_mask.with_fa4_bounds(long_lb if is_glob else short_lb, valid)
            else:
                lmask = long_mask if is_glob else short_mask
            lo_l = qb_lo[l] if qb_lo is not None else None
            hi_l = qb_hi[l] if qb_hi is not None else None
            if rmode == "dots":
                fn = eqx.filter_checkpoint(blk, policy=jax.checkpoint_policies.checkpoint_dots)
            elif rmode == "full":
                fn = eqx.filter_checkpoint(blk, policy=None)
            elif rmode.startswith("dots_"):
                # e.g. "dots_10": first 10 layers checkpoint_dots, last 2 layers no remat!
                k_ckpt = int(rmode.split("_")[1])
                fn = (
                    eqx.filter_checkpoint(blk, policy=jax.checkpoint_policies.checkpoint_dots)
                    if l < k_ckpt
                    else blk
                )
            elif rmode.startswith("hybrid_"):
                k_ckpt = int(rmode.split("_")[1])
                fn = eqx.filter_checkpoint(blk, policy=None) if l < k_ckpt else blk
            else:
                fn = blk
            return fn(
                completed_t,
                u_in,
                lmask,
                is_glob,
                cos,
                sin,
                doc_start,
                token_tables[l],
                gram_value,
                link_ids,
                token_ids,
                lo_l,
                hi_l,
                collect_qb=collect_qb,
                use_bar=cfg.use_block_attn_res,
            )

        qb_list = []
        if cfg.use_block_attn_res:
            completed: list[jax.Array] = [hidden]
            for g in range(cfg.num_layers // 2):
                u: jax.Array | None = None
                comp_t = tuple(completed)
                for off in range(2):
                    l = 2 * g + off
                    u, qb_out = _call_one(l, comp_t, u)
                    if collect_qb:
                        qb_list.append(qb_out)
                assert u is not None
                completed.append(u)
            hidden = _depth_mix_seq(tuple(completed), None, reshard(self.final_depth_q, P(None)))
        else:
            x = hidden
            for l in range(cfg.num_layers):
                x, qb_out = _call_one(l, (x,), None)
                if collect_qb:
                    qb_list.append(qb_out)
            hidden = x

        hidden = self.final_gated_norm(self.final_norm(hidden))
        return hidden, qb_list

    def forward_train(self, token_ids: jax.Array, segment_ids: jax.Array, qb_lo: jax.Array, qb_hi: jax.Array, features):
        cfg = self.config
        B, S = token_ids.shape
        hidden, long_mask, short_mask, long_lb, short_lb, valid, cos, sin, doc_start, grams = self._embed_and_metadata(
            token_ids, segment_ids, features[-2]
        )
        hidden, qb_list = self._run_layers(
            hidden, long_mask, short_mask, grams, long_lb, short_lb, valid, cos, sin, doc_start, features[-1], token_ids, qb_lo, qb_hi,
            collect_qb=True,
        )
        counts_loc = jnp.stack([q[0] for q in qb_list], axis=0)
        lo_obs = jnp.stack([q[1] for q in qb_list], axis=0)
        hi_obs = jnp.stack([q[2] for q in qb_list], axis=0)

        counts = jnp.sum(counts_loc, axis=1).astype(jnp.float32)
        next_lo = jnp.min(lo_obs, axis=1) - 1.5
        next_hi = jnp.maximum(jnp.max(hi_obs, axis=1) + 1.5, next_lo + 1e-3)
        sub_tokens = float((B * S) // _QB_SUBSAMPLE)
        target_rank = sub_tokens * cfg.num_experts_per_token / cfg.num_experts
        bw = ((qb_hi - qb_lo) / _QB_BINS)[:, None]
        cum_top = jnp.cumsum(counts[:, :, ::-1], axis=-1)[:, :, ::-1]
        bstar = jnp.clip(jnp.sum((cum_top >= target_rank).astype(jnp.int32), axis=-1) - 1, 0, _QB_BINS - 1)
        ct_b = jnp.take_along_axis(cum_top, bstar[..., None], axis=-1)[..., 0]
        h_b = jnp.take_along_axis(counts, bstar[..., None], axis=-1)[..., 0]
        qb_beta = qb_lo[:, None] + bstar.astype(jnp.float32) * bw + bw * (ct_b - target_rank) / jnp.maximum(h_b, 1.0)
        return hidden, qb_beta, next_lo, next_hi

