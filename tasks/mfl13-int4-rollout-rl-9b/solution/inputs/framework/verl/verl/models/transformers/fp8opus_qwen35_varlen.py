# Derived from the paired public-method patch; a second research run adds checkpoint-local context custody.
# fp8 (dense FP8 RL research, 2026-10-22): packed-sequence (varlen) support
# for HF transformers 5.3 Qwen3.5 when verl trains with use_remove_padding=True.
#
# transformers 5.3 Qwen3_5GatedDeltaNet passes no cu_seqlens/seq_idx to its causal
# conv1d or chunk_gated_delta_rule, so packing several samples into one row lets
# the conv window and recurrent state flow across sample boundaries. Its full
# attention layers also receive 3-row mRoPE position_ids, which the generic FA2
# packed-sequence detector flattens into a wrong cu_seqlens. This patch derives
# cu_seqlens once from the text position ids (each packed sample restarts at 0)
# and passes them explicitly to fla (GatedDeltaNet) and flash-attention.
import contextvars
import logging
import os

import torch

logger = logging.getLogger(__name__)

_CU_SEQLENS: contextvars.ContextVar = contextvars.ContextVar("fp8opus_qwen35_cu_seqlens", default=None)


def _text_positions(position_ids):
    if position_ids is None:
        return None
    if position_ids.ndim == 3:  # (4|3, B, T): row 0 is text (4 rows) or all rows equal for text-only
        return position_ids[0]
    return position_ids


def _cu_seqlens_from_positions(pos: torch.Tensor):
    pos = pos.reshape(-1)
    starts = (pos == 0).nonzero().view(-1)
    if starts.numel() == 0 or int(starts[0]) != 0:
        starts = torch.cat([starts.new_zeros(1), starts])
    cu = torch.cat([starts, starts.new_tensor([pos.numel()])]).to(torch.int32)
    return cu


def _varlen_gated_delta_net_forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
    from fla.modules.conv.causal_conv1d import causal_conv1d as fla_causal_conv1d
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gated_delta_rule
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_mask_to_padding_states

    cu = _CU_SEQLENS.get()
    if cu is None or cache_params is not None or hidden_states.shape[0] != 1:
        return self._fp8opus_orig_forward(
            hidden_states, cache_params=cache_params, cache_position=cache_position, attention_mask=attention_mask
        )
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    cu_long = cu.to(torch.long)

    mixed_qkv = self.in_proj_qkv(hidden_states)  # [1, T, conv_dim]
    z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    mixed_qkv, _ = fla_causal_conv1d(
        x=mixed_qkv,
        weight=self.conv1d.weight.squeeze(1),
        bias=self.conv1d.bias,
        activation=self.activation,
        cu_seqlens=cu_long,
    )
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta = b.sigmoid()
    g = -self.A_log.float().exp() * torch.nn.functional.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

    core_attn_out, _ = fla_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_long,
    )
    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
    return self.out_proj(core_attn_out)


def _wrap_text_model_forward(orig_forward):
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, cache_position=None, **kwargs):
        text_pos = _text_positions(position_ids)
        batch = (input_ids if input_ids is not None else inputs_embeds).shape[0]
        packed = (
            text_pos is not None
            and batch == 1
            and attention_mask is None
            and not use_cache
            and past_key_values is None
            and "cu_seq_lens_q" not in kwargs
        )
        if not packed:
            return orig_forward(self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
                                cache_position=cache_position, **kwargs)
        cu = _cu_seqlens_from_positions(text_pos)
        max_len = int((cu[1:] - cu[:-1]).max())
        kwargs.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max_len, max_length_k=max_len)
        token = _CU_SEQLENS.set(cu)
        try:
            return orig_forward(self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
                                cache_position=cache_position, **kwargs)
        finally:
            _CU_SEQLENS.reset(token)

    forward._fp8opus_wrapped = True
    return forward


def _wrap_decoder_forward(orig_forward):
    # HF GradientCheckpointingLayer retains kwargs in partial(super().__call__, **kwargs).
    # Establish context INSIDE that checkpointed call so backward recomputation
    # sees the same sequence boundaries after TextModel.forward has returned.
    from functools import wraps
    @wraps(orig_forward)
    def forward(self, *args, **kwargs):
        token = _CU_SEQLENS.set(kwargs.get("cu_seq_lens_q"))
        try:
            return orig_forward(self, *args, **kwargs)
        finally:
            _CU_SEQLENS.reset(token)
    forward._astra_checkpoint_context = True
    return forward


def apply_qwen35_varlen_patch() -> bool:
    if os.environ.get("FP8OPUS_QWEN35_VARLEN", "1") != "1":
        logger.warning("fp8opus: Qwen3.5 varlen patch disabled by FP8OPUS_QWEN35_VARLEN")
        return False
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    if not getattr(m.Qwen3_5TextModel.forward, "_fp8opus_wrapped", False):
        m.Qwen3_5TextModel.forward = _wrap_text_model_forward(m.Qwen3_5TextModel.forward)
    if not getattr(m.Qwen3_5DecoderLayer.forward, "_astra_checkpoint_context", False):
        m.Qwen3_5DecoderLayer.forward = _wrap_decoder_forward(m.Qwen3_5DecoderLayer.forward)
    if not hasattr(m.Qwen3_5GatedDeltaNet, "_fp8opus_orig_forward"):
        m.Qwen3_5GatedDeltaNet._fp8opus_orig_forward = m.Qwen3_5GatedDeltaNet.forward
        m.Qwen3_5GatedDeltaNet.forward = _varlen_gated_delta_net_forward
    logger.info("fp8opus: applied Qwen3.5 varlen GatedDeltaNet/FA2 patch")
    return True
