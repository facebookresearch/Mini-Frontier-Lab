# SPDX-License-Identifier: Apache-2.0
# The recurrence follows vLLM's fused_recurrent.py (FLA, Copyright 2023-2025
# Songlin Yang, Yu Zhang). This specialization retains speculative updates.
import os
import torch

_REFERENCE_EXP = os.environ.get("FLA_USE_FAST_OPS", "0") != "1"

from vllm.triton_utils import tl, triton

from .op import exp

_VALUE_TILE = 16


def journal_depth(cache, spec):
    if (cache.mamba_cache_mode == "none" and spec is not None and spec.method == "mtp"
            and getattr(spec.draft_model_config.hf_text_config, "mtp_draft_vocab_size", None)):
        return spec.num_speculative_tokens
    return 0


def journal_shape(state_shape, depth):
    heads, values, keys = state_shape
    bv = 32 if heads==32 and values==keys==128 else min(triton.next_power_of_2(values), _VALUE_TILE)
    # Private storage per value tile avoids a read/write race between CTAs
    # replaying the last step and CTAs already writing this step.
    entry = triton.cdiv(keys + bv + 1, 8) * 8
    return heads, triton.cdiv(values, bv), depth, entry


@triton.jit
def _recurrent_verify(Q, Kptr, Vptr, G, Beta, Out, State, Journal, Starts,
                      Slots, Accepted, state_stride: tl.constexpr,
                      journal_stride: tl.constexpr, row_stride: tl.constexpr,
                      q_token_stride: tl.constexpr, k_token_stride: tl.constexpr,
                      v_token_stride: tl.constexpr,
                      H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                      DEPTH: tl.constexpr, ENTRY: tl.constexpr, SCALE: tl.constexpr,
                      BV: tl.constexpr, BK: tl.constexpr):
    tile, nh = tl.program_id(0), tl.program_id(1)
    row, head = nh // HV, nh % HV
    start = tl.load(Starts + row)
    end = tl.load(Starts + row + 1)
    slot = tl.load(Slots + row * row_stride).to(tl.int64)
    if start == end or slot < 0:
        return

    kx = tl.arange(0, BK)
    vy = tile * BV + tl.arange(0, BV)
    h_ptr = State + slot * state_stride + head * V * K + vy[:, None] * K + kx[None, :]
    valid = (vy[:, None] < V) & (kx[None, :] < K)
    h = tl.load(h_ptr, valid, other=0.).to(tl.float32)

    entries = Journal + slot * journal_stride + (head * tl.cdiv(V, BV) + tile) * DEPTH * ENTRY
    count = tl.load(Accepted + row) - 1
    for d in range(count):
        saved = entries + d * ENTRY
        key = tl.load(saved + kx, kx < K, other=0.)
        delta = tl.load(saved + K + tl.arange(0, BV), vy < V, other=0.)
        decay = tl.load(saved + K + BV)
        h = h * decay
        h = tl.fma(delta[:, None], key[None, :], h)

    for t in range(start, end):
        key_offset = head // (HV // H) * K + kx
        value_offset = (t * HV + head) * V + vy
        query = tl.load(Q + t * q_token_stride + key_offset, kx < K, other=0.).to(tl.float32)
        key = tl.load(Kptr + t * k_token_stride + key_offset, kx < K, other=0.).to(tl.float32)
        value = tl.load(Vptr + t * v_token_stride + head * V + vy, vy < V, other=0.).to(tl.float32)
        query = query / tl.sqrt(tl.sum(query * query) + 1.e-6)
        key = key / tl.sqrt(tl.sum(key * key) + 1.e-6)
        query *= SCALE
        decay = exp(tl.load(G + t * HV + head).to(tl.float32))
        beta = tl.load(Beta + t * HV + head).to(tl.float32)
        h *= decay
        delta = (value - tl.sum(h * key[None, :], 1)) * beta
        h += delta[:, None] * key[None, :]
        result = tl.sum(h * query[None, :], 1)
        tl.store(Out + value_offset, result, vy < V)

        if t == start:
            # The input at offset zero was already emitted by the target.
            tl.store(h_ptr, h, valid)
        else:
            saved = entries + (t - start - 1) * ENTRY
            tl.store(saved + kx, key, kx < K)
            tl.store(saved + K + tl.arange(0, BV), delta, vy < V)
            tl.store(saved + K + BV, decay)


def recurrent_verify(q, k, v, g, beta, state, journal, starts, slots, accepted, out=None):
    heads, keys = k.shape[-2:]
    value_heads, values = v.shape[-2:]
    bv = 32 if value_heads==32 and values==keys==128 else min(triton.next_power_of_2(values), _VALUE_TILE)
    if out is None:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if (_REFERENCE_EXP and heads==16 and value_heads==32 and keys==values==128 and
            q.dtype==k.dtype==v.dtype==torch.bfloat16 and state.dtype==journal.dtype==torch.float32):
        from .spec_journal import run
        return run(q,k,v,g,beta,out,state,journal,starts,slots,accepted)
    grid = (triton.cdiv(values, bv), (starts.numel() - 1) * value_heads)
    _recurrent_verify[grid](
        q, k, v, g, beta, out, state, journal, starts, slots, accepted,
        state.stride(0), journal.stride(0), slots.stride(0),
        q.stride(1), k.stride(1), v.stride(1), heads, value_heads, keys, values,
        journal.size(-2), journal.size(-1),
        keys ** -0.5, bv, triton.next_power_of_2(keys), num_warps=1, num_stages=3,
    )
    return out
