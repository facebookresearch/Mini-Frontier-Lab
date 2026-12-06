"""Torch-only execution helpers shared by production and CPU contract tests."""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .metadata import derive_flash_metadata, make_selection_plan


def continue_logits(first_band, head, rms_norm_eps):
    x = first_band.float()
    x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
    return head(x.to(first_band.dtype)).squeeze(-1).float()


@contextmanager
def selected_attention_context(context, layer_names, plan, block_size):
    if type(context.attn_metadata) is not dict or type(context.slot_mapping) is not dict:
        raise ValueError("Selected KV requires an ordinary non-DBO forward context")
    replaced = []
    derived = {}
    try:
        for name in layer_names:
            if name not in context.attn_metadata or name not in context.slot_mapping:
                raise ValueError("Native allocator omitted an extra-band Attention cache: " + name)
            base = context.attn_metadata[name]
            key = id(base)
            if key not in derived:
                derived[key] = derive_flash_metadata(base, plan, block_size)
            metadata, slots = derived[key]
            if metadata is None:
                raise ValueError("An empty selection must skip the entire second pass")
            replaced.append((name, base, context.slot_mapping[name]))
            context.attn_metadata[name], context.slot_mapping[name] = metadata, slots
        yield
    finally:
        for name, metadata, slots in reversed(replaced):
            context.attn_metadata[name], context.slot_mapping[name] = metadata, slots


def execute_band(model, input_ids, positions, *, context, batch=None,
                 inputs_embeds=None, profiling=False):
    """Execute actual shared blocks; count only completed extra-block work.

    Native vLLM defers one residual addition to the next fused layernorm.
    Re-entry materializes that sum in model dtype, as the training model's
    plain layer-output re-entry does. Unselected rows retain their native
    hidden/residual pair and therefore the original depth-one computation.
    """
    hidden = model.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
    residual = None
    a, b = model.band_start, model.band_end
    for layer in model.model.layers[:b]:
        hidden, residual = layer(positions, hidden, residual)
    first_band = hidden if residual is None else hidden + residual
    count = positions.numel()
    mode = model.depth_trace_state.mode
    if profiling or mode == "deep":
        selected = torch.ones(count, dtype=torch.bool, device=hidden.device)
    elif mode == "replay":
        selected = torch.tensor(batch.replay_depths, device=hidden.device) == 2
    elif mode == "adaptive":
        logits = continue_logits(first_band, model.continue_head, model.config.rms_norm_eps)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite continue-head output")
        selected = logits >= model.depth_threshold
    else:
        raise ValueError("Native off mode must delegate unchanged to the stock model")
    model.check_selection_consensus(selected)
    chosen = selected.detach().cpu().tolist()
    selected_depths = [1 + int(x) for x in chosen]
    executed_depths = [1] * count
    if any(chosen):
        ids = torch.nonzero(selected, as_tuple=False).flatten()
        deeper = first_band.index_select(0, ids)
        deep_positions = positions.index_select(0, ids)
        deep_residual = None

        def run_extra():
            nonlocal deeper, deep_residual
            for layer in model.loop_layers:
                deeper, deep_residual = layer(deep_positions, deeper, deep_residual)

        if profiling:
            run_extra()
        else:
            plan = make_selection_plan(batch.request_ids, batch.query_start_loc,
                                       batch.positions, chosen, batch.previous_selected_counts)
            with selected_attention_context(context, model.loop_attention_names,
                                            plan, model.block_size):
                run_extra()
        if deep_residual is None:
            raise RuntimeError("Shared decoder band did not produce its native residual pair")
        hidden = hidden.index_copy(0, ids, deeper)
        residual = residual.index_copy(0, ids, deep_residual)
        for i in ids.detach().cpu().tolist():
            executed_depths[i] = 2
    for layer in model.model.layers[b:]:
        hidden, residual = layer(positions, hidden, residual)
    hidden, _ = model.model.norm(hidden, residual)
    return hidden, selected_depths, executed_depths
