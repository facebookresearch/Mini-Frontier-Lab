"""Project the rows the backbone actually produced in a bounded replay prefill.

The target's replay layers scatter zero auxiliary states for all other rows.
The DSpark combiner, WKV and RMSNorm have no bias and map zero to zero. Scatter
the projected nonzero rows into a narrow KV buffer before the original insert,
including zero records for any still-resident slots. Chunked prefill and
prefix-cache reuse retain exactly the original slot/position behavior.
"""
import torch


def store(spec, n, aux, graph_tokens):
    spec._dsv_compact = None
    rows = getattr(spec, "_dsv_replay_rows", None)
    if (rows is None or not aux or n < 2048 or rows.numel() * 3 >= n
            or (graph_tokens and spec._aux_staging is None)):
        return False
    if graph_tokens:
        # The captured draft graph independently projects this leading part.
        g = min(n, graph_tokens)
        torch.cat([h[:g] for h in aux], dim=-1, out=spec._aux_staging[:g])
    local = torch.cat([h.index_select(0, rows) for h in aux], dim=-1)
    spec._dsv_compact = (rows, spec.model.combine_hidden_states(local), n)
    return True


def precompute(spec, start, end, dummy_run):
    compact = getattr(spec, "_dsv_compact", None)
    if compact is None:
        return False
    rows, main, n = compact
    assert end == n and not dummy_run
    spec._dsv_compact = None
    from vllm.models.deepseek_v41.nvidia.dspark import _insert_context_kv
    positions = spec.context_positions[start:end]
    for i, layer in enumerate(spec.model.model.layers):
        attn = layer.attn
        qr_kv, _ = attn.fused_wqa_wkv(main)
        kv = attn.kv_norm(qr_kv[..., attn.q_lora_rank:])
        # The untrimmed auxiliary outputs were zero; the narrow, dense KV is
        # enough to reproduce all the old insertions, including those zeros.
        full = kv.new_zeros((n, kv.shape[-1])).index_copy_(0, rows, kv)
        g = spec._layer_group_idx[i] if spec._layer_group_idx is not None else 0
        _insert_context_kv(attn, full[start:end], positions,
                           spec._context_slot_mappings[g][start:end])
    return True
