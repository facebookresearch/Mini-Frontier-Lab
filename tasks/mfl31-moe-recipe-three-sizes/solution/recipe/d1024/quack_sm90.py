"""Hopper (SM90) QuACK WGMMA+TMA grouped MoE GEMMs + zero-atomic Sonic gather/combine."""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
import numpy as np

import cutlass
import cutlass.cute as cute
import cutlass.jax as cjax
from haliax.jax_utils import tree_checkpoint_name
from haliax.nn.ragged_dot import ragged_dot
from levanter.cutlass_kernel_cache import cute_launcher_factory, cutlass_call
from levanter.grug._moe.common import (
    _CHECKPOINT_DISPATCH_INPUT,
    _CHECKPOINT_DISPATCH_OUTPUT,
    _pack_pairs_u32,
    _prepare_moe_dispatch_indices_with_assignment_ids,
    _swiglu_gate_up_backward,
    _unpack_pairs_u32,
    _zero_inactive_grouped_rows,
    split_moe_w13_output,
)
from levanter.grug._moe.sonic import sonic_gather_sum, sonic_gather_sum_available
from quack.cute_dsl_utils import get_max_active_clusters
from quack.epilogue.library import linear_act_mod
from quack.gemm_default_epi import GemmDefaultEpiMixin, GemmDefaultSm90
from quack.gemm_tvm_ffi_utils import make_scheduler_args, make_varlen_args
from quack.rounding import RoundingMode

_ACC = cutlass.Float32
_FALLBACK_MAX_ACTIVE_CLUSTERS = 132
_QUACK_USE_PDL = False
_FEATURE_ALIGNMENT = 8
_JAX_TO_CUTE = {
    jnp.dtype(jnp.bfloat16): cutlass.BFloat16,
    jnp.dtype(jnp.float16): cutlass.Float16,
    jnp.dtype(jnp.float32): cutlass.Float32,
}


def _cute_dtype(dt):
    return _JAX_TO_CUTE[jnp.dtype(dt)]


def _max_active_clusters(cluster_mnk) -> int:
    if jax.default_backend() == "cpu":
        return _FALLBACK_MAX_ACTIVE_CLUSTERS
    return get_max_active_clusters(cluster_mnk[0] * cluster_mnk[1])


@cute_launcher_factory
def _build_dgated_sm90_launcher(*, a_dtype, tile_mn, cluster_mnk, max_active_clusters, max_swizzle):
    from quack.epilogue.library import dgated_mod
    mod=dgated_mod("swiglu",has_scale=False,has_reduce=False)
    gemm_cls=mod._mint(kind_sig=(("c","c"),), sm=9,paired_acc=False,packed_c=True,prepass_sig=(),
                       rounding=RoundingMode.RN,arg_forms=(),add_to_output=False)

    @cute.jit
    def launcher(stream,mA,mB,mGU,cu,mD,mH):
        gemm=gemm_cls(_ACC,a_dtype,tile_mn,cluster_mnk,gather_A=False,use_clc_persistence=False,use_pdl=False)
        gemm.implicit_dtype=a_dtype
        gemm.cd_packed="n"
        epi=gemm_cls.EpilogueArguments(mAuxOut=mH)
        scheduler=make_scheduler_args(max_active_clusters,max_swizzle,None)
        gemm(mA,mB,mD,mGU,epi,scheduler,make_varlen_args(cu,None,None),stream)
    return launcher


def quack_dgated(dy,w2,gu,cu,*,tile_mn=(128,128),cluster_mnk=(2,1,1),max_swizzle=8):
    launcher=_build_dgated_sm90_launcher(a_dtype=_cute_dtype(dy.dtype),tile_mn=tile_mn,cluster_mnk=cluster_mnk,
        max_active_clusters=_max_active_clusters(cluster_mnk),max_swizzle=max_swizzle)
    ts=cjax.TensorSpec
    mat=ts(divisibility=(1,_FEATURE_ALIGNMENT),static=False)
    call=cutlass_call(launcher,output_shape_dtype=(
        jax.ShapeDtypeStruct(gu.shape,dy.dtype),jax.ShapeDtypeStruct((dy.shape[0],gu.shape[-1]//2),dy.dtype)),
        input_spec=(mat,ts(mode=(0,1,2),divisibility=(1,1,_FEATURE_ALIGNMENT),static=False),mat,ts(static=False)),
        output_spec=(mat,mat), use_static_tensors=False)
    return call(dy,w2,gu,cu)


@jax.custom_vjp
def interleave_gate_up_sharded(gate: jax.Array, up: jax.Array) -> jax.Array:
    if gate.dtype.itemsize != 2:
        return jnp.stack([gate, up], axis=-1).reshape(*gate.shape[:-1], 2 * gate.shape[-1])
    return _pack_pairs_u32(gate, up)


def _interleave_fwd(gate, up):
    return interleave_gate_up_sharded(gate, up), (gate.dtype.itemsize == 2,)


def _interleave_bwd(res, ct):
    (is_16bit,) = res
    if is_16bit:
        return _unpack_pairs_u32(ct)
    return ct[..., 0::2], ct[..., 1::2]


interleave_gate_up_sharded.defvjp(_interleave_fwd, _interleave_bwd)


@cute_launcher_factory
def _build_gated_sm90_launcher(
    *, a_dtype, tile_mn, cluster_mnk, activation, max_active_clusters, max_swizzle
):
    epilogue = linear_act_mod(activation, gated=True, has_c=False, has_rowvec=False, has_colvec=False)
    gemm_type = epilogue._mint(
        kind_sig=(),
        sm=9,
        paired_acc=True,
        packed_c=False,
        prepass_sig=(),
        rounding=RoundingMode.RN,
        arg_forms=(),
        add_to_output=False,
    )

    @cute.jit
    def launcher(stream, mA, mB, mCuSeqlens, mD, mPostAct):
        gemm = gemm_type(
            _ACC,
            a_dtype,
            tile_mn,
            cluster_mnk,
            gather_A=False,
            use_clc_persistence=False,
            use_pdl=_QUACK_USE_PDL,
        )
        epi_args = gemm_type.EpilogueArguments(mAuxOut=mPostAct)
        scheduler_args = make_scheduler_args(max_active_clusters, max_swizzle, None)
        varlen_args = make_varlen_args(mCuSeqlens, None, None)
        gemm(mA, mB, mD, None, epi_args, scheduler_args, varlen_args, stream)

    return launcher


@cute_launcher_factory
def _build_plain_sm90_launcher(
    *, a_dtype, tile_mn, cluster_mnk, max_active_clusters, max_swizzle, ragged_axis
):
    build_varlen_args = (
        (lambda cu: make_varlen_args(cu, None, None))
        if ragged_axis == "m"
        else (lambda cu: make_varlen_args(None, cu, None))
    )

    @cute.jit
    def launcher(stream, mA, mB, mCuSeqlens, mD):
        gemm = GemmDefaultSm90(
            _ACC,
            a_dtype,
            tile_mn,
            cluster_mnk,
            gather_A=False,
            use_clc_persistence=False,
            use_pdl=_QUACK_USE_PDL,
        )
        epi_args = GemmDefaultEpiMixin.EpilogueArguments()
        scheduler_args = make_scheduler_args(max_active_clusters, max_swizzle, None)
        gemm(mA, mB, mD, None, epi_args, scheduler_args, build_varlen_args(mCuSeqlens), stream)

    return launcher


def quack_sm90_gated_grouped_gemm(
    x_sort,
    w_gate_up_il,
    cu_seqlens,
    *,
    activation="swiglu",
    tile_mn=(128, 256),
    cluster_mnk=(2, 1, 1),
    max_swizzle=8,
    return_preact=False,
):
    M, K = x_sort.shape
    N2 = w_gate_up_il.shape[2]
    N = N2 // 2
    launcher = _build_gated_sm90_launcher(
        a_dtype=_cute_dtype(x_sort.dtype),
        tile_mn=tile_mn,
        cluster_mnk=cluster_mnk,
        activation=activation,
        max_active_clusters=_max_active_clusters(cluster_mnk),
        max_swizzle=max_swizzle,
    )
    ts = cjax.TensorSpec
    call = cutlass_call(
        launcher,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((M, N2), x_sort.dtype),
            jax.ShapeDtypeStruct((M, N), x_sort.dtype),
        ),
        input_spec=(
            ts(divisibility=(1, _FEATURE_ALIGNMENT), static=False),
            ts(mode=(0, 2, 1), divisibility=(1, 1, _FEATURE_ALIGNMENT), static=False),
            ts(static=False),
        ),
        output_spec=(
            ts(divisibility=(1, _FEATURE_ALIGNMENT), static=False),
            ts(divisibility=(1, _FEATURE_ALIGNMENT), static=False),
        ),
        use_static_tensors=False,
    )
    preact, postact = call(x_sort, w_gate_up_il, cu_seqlens.astype(jnp.int32))
    return (preact, postact) if return_preact else postact


def quack_sm90_grouped_gemm(
    a,
    w,
    cu_seqlens,
    *,
    b_major="n",
    tile_mn=(128, 256),
    cluster_mnk=(2, 1, 1),
    max_swizzle=8,
):
    M = a.shape[0]
    N = w.shape[2] if b_major == "n" else w.shape[1]
    if cu_seqlens.shape[0] == 97 and N == 384:
        tile_mn = (128,192)
        cluster_mnk = (2, 1, 1)
    ts = cjax.TensorSpec
    launcher = _build_plain_sm90_launcher(
        ragged_axis="m",
        a_dtype=_cute_dtype(a.dtype),
        max_active_clusters=_max_active_clusters(cluster_mnk),
        tile_mn=tile_mn,
        cluster_mnk=cluster_mnk,
        max_swizzle=max_swizzle,
    )
    call = cutlass_call(
        launcher,
        output_shape_dtype=jax.ShapeDtypeStruct((M, N), a.dtype),
        input_spec=(
            ts(divisibility=(1, _FEATURE_ALIGNMENT), static=False),
            ts(mode=(0, 2, 1) if b_major == "n" else (0, 1, 2), divisibility=(1, 1, _FEATURE_ALIGNMENT), static=False),
            ts(static=False),
        ),
        output_spec=(ts(divisibility=(1, _FEATURE_ALIGNMENT), static=False),),
        use_static_tensors=False,
    )
    return call(a, w, cu_seqlens.astype(jnp.int32))


def quack_sm90_grouped_wgrad(
    lhs,
    rhs,
    cu_seqlens,
    *,
    tile_mn=(128, 256),
    cluster_mnk=(2, 1, 1),
    max_swizzle=8,
):
    N = rhs.shape[1]
    if cu_seqlens.shape[0] == 97 and N == 384:
        tile_mn = (128,192)
        cluster_mnk = (2, 1, 1)
    ts = cjax.TensorSpec
    launcher = _build_plain_sm90_launcher(
        ragged_axis="k",
        a_dtype=_cute_dtype(lhs.dtype),
        max_active_clusters=_max_active_clusters(cluster_mnk),
        tile_mn=tile_mn,
        cluster_mnk=cluster_mnk,
        max_swizzle=max_swizzle,
    )
    call = cutlass_call(
        launcher,
        output_shape_dtype=jax.ShapeDtypeStruct((cu_seqlens.shape[0] - 1, lhs.shape[1], rhs.shape[1]), lhs.dtype),
        input_spec=(
            ts(mode=(1, 0), divisibility=(1, _FEATURE_ALIGNMENT), static=False),
            ts(mode=(1, 0), divisibility=(1, _FEATURE_ALIGNMENT), static=False),
            ts(static=False),
        ),
        output_spec=(ts(divisibility=(1, 1, _FEATURE_ALIGNMENT), static=False),),
        use_static_tensors=False,
    )
    return call(lhs, rhs, cu_seqlens.astype(jnp.int32))


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def gather_tokens_zero_atomic(x, token_ids_sort, dispatch_positions, topk: int, tokens: int, use_sonic: bool):
    del dispatch_positions, topk, tokens, use_sonic
    return x[token_ids_sort]


def _gather_tokens_fwd(x, token_ids_sort, dispatch_positions, topk: int, tokens: int, use_sonic: bool):
    return x[token_ids_sort], dispatch_positions


def _gather_tokens_bwd(topk: int, tokens: int, use_sonic: bool, dispatch_positions, dout_sort):
    if use_sonic:
        ones = jnp.ones((tokens, topk), dtype=jnp.float32)
        dx = sonic_gather_sum(dout_sort, dispatch_positions, ones).astype(dout_sort.dtype)
    else:
        dx = jnp.sum(dout_sort[dispatch_positions], axis=1, dtype=jnp.float32).astype(dout_sort.dtype)
    pos_ct = np.zeros(dispatch_positions.shape, dtype=jax.dtypes.float0)
    ids_ct = np.zeros((tokens * topk,), dtype=jax.dtypes.float0)
    return dx, ids_ct, pos_ct


gather_tokens_zero_atomic.defvjp(_gather_tokens_fwd, _gather_tokens_bwd)


_TILE_KW = dict(tile_mn=(128, 256), cluster_mnk=(2, 1, 1))


@functools.partial(jax.custom_vjp, nondiff_argnums=(6,7))
def lean_quack_moe(xl, token_ids_sort, dispatch_pos, w13_il, moe_w2, cu, topk: int, compressed:bool):
    x_disp = xl[token_ids_sort]
    _gu, h = quack_sm90_gated_grouped_gemm(x_disp, w13_il, cu, return_preact=True, **_TILE_KW)
    return quack_sm90_grouped_gemm(h, moe_w2, cu, b_major="n", **_TILE_KW)


def _lean_quack_fwd(xl, token_ids_sort, dispatch_pos, w13_il, moe_w2, cu, topk: int, compressed:bool):
    x_disp = xl[token_ids_sort]
    gu, h = quack_sm90_gated_grouped_gemm(x_disp, w13_il, cu, return_preact=True, **_TILE_KW)
    y = quack_sm90_grouped_gemm(h, moe_w2, cu, b_major="n", **_TILE_KW)
    return y, (xl, token_ids_sort, dispatch_pos, w13_il, moe_w2, _store(gu) if compressed else gu, cu)


def _lean_quack_bwd(topk: int, compressed:bool, res, dy):
    xl, token_ids_sort, dispatch_pos, w13_il, moe_w2, gu, cu = res
    gu=_load(gu) if compressed else gu
    d_gu,h = quack_dgated(dy,moe_w2,gu,cu)
    dw2 = quack_sm90_grouped_wgrad(h, dy, cu, **_TILE_KW)
    dx_disp = quack_sm90_grouped_gemm(d_gu, w13_il, cu, b_major="k", **_TILE_KW)
    x_disp = xl[token_ids_sort]
    dw13_il = quack_sm90_grouped_wgrad(x_disp, d_gu, cu, **_TILE_KW)
    tokens = dispatch_pos.shape[0]
    ones = jnp.ones((tokens, topk), dtype=jnp.float32)
    if topk == 1:
        dxl = dx_disp[dispatch_pos[:, 0]]
    elif sonic_gather_sum_available():
        dxl = sonic_gather_sum(dx_disp, dispatch_pos, ones).astype(xl.dtype)
    else:
        dxl = jnp.sum(dx_disp[dispatch_pos], axis=1, dtype=jnp.float32).astype(xl.dtype)
    z_ids = np.zeros(token_ids_sort.shape, dtype=jax.dtypes.float0)
    z_pos = np.zeros(dispatch_pos.shape, dtype=jax.dtypes.float0)
    z_cu = np.zeros(cu.shape, dtype=jax.dtypes.float0)
    return dxl, z_ids, z_pos, dw13_il, dw2, z_cu


lean_quack_moe.defvjp(_lean_quack_fwd, _lean_quack_bwd)


def _store(x):
    # The forward GEMMs and expert outputs remain BF16. Save their large
    # residuals in scaled E4M3 for the activation derivative and router gradient.
    return jnp.clip(8.*x,-448.,448.).astype(jnp.float8_e4m3fn)


def _load(x):
    return x.astype(jnp.bfloat16)*0.125


@jax.custom_vjp
def _combine_training(x,pos,cw):
    return sonic_gather_sum(x,pos,cw)


def _cf(x,pos,cw):
    return sonic_gather_sum(x,pos,cw),(_store(x),pos,cw)


def _cb(res,dy):
    from levanter.grug._moe.sonic import _sonic_gather_sum_bwd
    x,pos,cw=res
    return _sonic_gather_sum_bwd((_load(x),pos,cw),dy)


_combine_training.defvjp(_cf,_cb)


def run_local_moe(
    xl: jax.Array,
    sel_l: jax.Array,
    cw_l: jax.Array,
    w13_il_rep: jax.Array,
    w2_rep: jax.Array,
    *,
    num_experts: int, compressed:bool=False,
) -> jax.Array:
    """Dropless local MoE execution on one device shard."""
    tokens, topk = sel_l.shape
    valid = jnp.ones((tokens,), dtype=jnp.bool_)
    token_ids_sort, dispatch_pos, group_sizes, _ = _prepare_moe_dispatch_indices_with_assignment_ids(
        sel_l, valid, num_experts=num_experts
    )
    use_sonic = sonic_gather_sum_available()
    cu_tail = jnp.cumsum(group_sizes).astype(jnp.int32)

    if jax.default_backend() == "gpu" and xl.dtype == jnp.bfloat16:
        cu = jnp.concatenate([jnp.zeros((1,), jnp.int32), cu_tail])
        out_disp = lean_quack_moe(xl, token_ids_sort, dispatch_pos, w13_il_rep, w2_rep, cu, topk,compressed)
    else:
        x_disp = gather_tokens_zero_atomic(xl, token_ids_sort, dispatch_pos, topk, tokens, use_sonic)
        moe_dim = w2_rep.shape[1]
        gate_w, up_w = split_moe_w13_output(w13_il_rep, intermediate_dim=moe_dim, interleaved=True)
        w13_cat = jnp.concatenate([gate_w, up_w], axis=-1)
        w13_out = ragged_dot(x_disp, w13_cat, group_sizes)
        g, u = split_moe_w13_output(w13_out, intermediate_dim=moe_dim, interleaved=False)
        out_disp = ragged_dot(jax.nn.silu(g) * u, w2_rep, group_sizes)

    out_disp = tree_checkpoint_name(out_disp, _CHECKPOINT_DISPATCH_OUTPUT)
    if topk == 1 and compressed and jax.default_backend() == "gpu":
        from ..common.owned import combine
        return combine(out_disp, token_ids_sort, cw_l)
    if use_sonic:
        return (_combine_training if compressed else sonic_gather_sum)(out_disp,dispatch_pos,cw_l)
    return jnp.einsum(
        "tkd,tk->td",
        out_disp[dispatch_pos],
        cw_l.astype(out_disp.dtype),
        preferred_element_type=jnp.float32,
    ).astype(xl.dtype)
