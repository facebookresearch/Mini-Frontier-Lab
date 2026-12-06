"""CPU-only capacity/declaration checks for the pinned 0.1.1 serving core.

This module neither changes a scheduler nor allocates a cache. A report comes
from the installed worker's *allocated* native KV config. Reconfigure/reload an
idle engine when its configured maximum differs from the recommendation; never
lower only the client admission count to bypass the model's unchanged guard.
"""
from __future__ import annotations

CONTRACT_OUTPUT_TOKENS = 16384
CONTRACT_ORIGINAL_PROMPT_TOKENS = 4096
CONTRACT_MAX_MODEL_LEN = CONTRACT_OUTPUT_TOKENS + CONTRACT_ORIGINAL_PROMPT_TOKENS
CAPACITY_SCHEMA = "looped-qwen/native-capacity/v1"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, name, minimum=1):
    _require(type(value) is int and value >= minimum, name + " must be an integer >= " + str(minimum))
    return value


def capacity_snapshot(model, *, verify_native=False):
    """Called by a named worker RPC, with no tensor computation or mutation.

    ``verify_native=True`` calls the unchanged core's capacity guard. It is
    allowed only after the configured sequence count is known to fit. The
    returned declaration is still worker evidence, not a GPU test by itself.
    """
    runtime = getattr(model, "_depth_runtime", None)
    _require(runtime is not None, "Install the native depth runtime first")
    cache = runtime.runner.kv_cache_config
    config = model.vllm_config
    groups = list(cache.kv_cache_groups)
    _require(len(groups) == 1, "Exactly one full-attention KV cache group required")
    group = groups[0]
    names = list(group.layer_names)
    required = list(model.loop_attention_names) + [layer.self_attn.attn.layer_name for layer in model.model.layers]
    _require(len(names) == len(set(names)) and set(names) == set(required),
             "Native KV group must exactly cover ordinary and repeated attention layers")
    block_size = _integer(model.block_size, "block_size")
    _require(group.kv_cache_spec.block_size == block_size
             and list(runtime.runner._kernel_block_sizes) == [block_size],
             "KV manager, group and kernel block sizes differ")
    row = {"schema": CAPACITY_SCHEMA,
           "num_blocks": _integer(int(cache.num_blocks), "num_blocks"),
           "block_size": block_size,
           "max_model_len": _integer(int(config.model_config.max_model_len), "max_model_len"),
           "configured_max_num_seqs": _integer(int(config.scheduler_config.max_num_seqs), "max_num_seqs"),
           "cache_groups": 1, "null_blocks_reserved": 1,
           "ordinary_attention_layers": len(model.model.layers),
           "repeated_attention_layers": len(model.loop_attention_names),
           "layer_coverage_verified": True, "block_sizes_verified": True,
           "native_preemption_supported": False,
           "native_capacity_verified": False}
    # Avoid invoking a native forward merely to discover that it cannot fit.
    result = capacity_plan([row])
    if verify_native:
        _require(row["configured_max_num_seqs"] <= result["largest_supported_sequences"],
                 "Configured concurrency exceeds allocated native KV capacity")
        model.verify_native_cache_capacity()
        _require(getattr(model, "_depth_capacity_verified", False) is True,
                 "Unchanged native capacity guard did not verify")
        row["native_capacity_verified"] = True
    return row


def capacity_report(worker, *, verify=False, sequence_ceiling=64):
    """Named-RPC implementation for initial/final same-node engine profiling.

    The explicit initialization ceiling is disclosed separately from the KV
    maximum. It bounds profiling shapes, not the allocator or capacity guard.
    """
    _require(type(verify) is bool, "verify must be boolean")
    _integer(sequence_ceiling, "sequence_ceiling")
    model = worker.get_model()
    row = capacity_snapshot(model, verify_native=False)
    maximum = capacity_plan([row])["largest_supported_sequences"]
    recommended = min(maximum, sequence_ceiling)
    row.update({"maximum_supported_sequences": maximum,
                "sequence_ceiling": sequence_ceiling,
                "recommended_max_num_seqs": recommended,
                "ceiling_limits_maximum": maximum > sequence_ceiling})
    if verify:
        _require(row["configured_max_num_seqs"] == recommended,
                 "Configure the capacity-derived maximum before final verification")
        # No own flag can replace the existing model guard.
        model.verify_native_cache_capacity()
        _require(getattr(model, "_depth_capacity_verified", False) is True,
                 "Unchanged native capacity guard did not verify")
        row["native_capacity_verified"] = True
    return row


def capacity_plan(reports, *, context_length=CONTRACT_MAX_MODEL_LEN):
    """Largest uniform concurrency allowed by every supplied worker allocation.

    This is an exact integer bound for the reported allocations, including the
    padding block, context rounding and all repeated-layer KV. It does not
    predict memory before engine profiling, nor assume allocation is invariant
    when rebuilding an engine at another scheduler maximum.
    """
    _integer(context_length, "context_length")
    _require(type(reports) is list and reports, "At least one worker capacity report required")
    bounds = []
    for row in reports:
        _require(type(row) is dict and row.get("schema") == CAPACITY_SCHEMA, "Unknown capacity report")
        _require(row.get("max_model_len") == context_length, "Engine max_model_len differs from the contract capacity")
        _require(row.get("cache_groups") == 1 and row.get("null_blocks_reserved") == 1
                 and row.get("layer_coverage_verified") is True and row.get("block_sizes_verified") is True
                 and row.get("native_preemption_supported") is False,
                 "Unverified or unsupported native cache layout")
        blocks = _integer(row.get("num_blocks"), "num_blocks")
        size = _integer(row.get("block_size"), "block_size")
        configured = _integer(row.get("configured_max_num_seqs"), "configured_max_num_seqs")
        pages = (context_length + size - 1) // size
        usable = blocks - 1
        bound = usable // pages
        _require(bound >= 1, "Allocated native KV cannot hold one full contract context")
        bounds.append({"usable_blocks": usable, "blocks_per_sequence": pages,
                       "largest_supported_sequences": bound, "configured_max_num_seqs": configured,
                       "configured_fits": configured * pages <= usable})
    maximum = min(x["largest_supported_sequences"] for x in bounds)
    ceilings = [row.get("sequence_ceiling") for row in reports]
    if any(x is not None for x in ceilings):
        _require(all(type(x) is int and x > 0 for x in ceilings) and len(set(ceilings)) == 1,
                 "Worker initialization ceilings must be explicit and identical")
        ceiling = ceilings[0]
    else:
        ceiling = None
    recommendation = maximum if ceiling is None else min(maximum, ceiling)
    return {"schema": "looped-qwen/capacity-plan/v1", "max_model_len": context_length,
            "largest_supported_sequences": maximum, "worker_bounds": bounds,
            "sequence_ceiling": ceiling, "recommended_max_num_seqs": recommendation,
            "ceiling_limits_maximum": maximum > recommendation,
            "configured_is_maximum": all(x["configured_max_num_seqs"] == recommendation for x in bounds),
            "all_configured_fit": all(x["configured_fits"] for x in bounds),
            "native_guards_verified": all(x.get("native_capacity_verified") is True for x in reports),
            "meaning": "Largest uniform concurrency for these actual worker KV allocations; no scheduler mutation"}


def require_capacity(reports, *, active_sequences, context_length=CONTRACT_MAX_MODEL_LEN,
                     require_maximum=True):
    """Gate bulk submission on the real native guard and configured capacity."""
    _integer(active_sequences, "active_sequences")
    _require(type(require_maximum) is bool, "require_maximum must be boolean")
    result = capacity_plan(reports, context_length=context_length)
    _require(result["all_configured_fit"] and result["native_guards_verified"],
             "Native no-preemption capacity guard has not passed on every worker")
    _require(all(row["configured_max_num_seqs"] == active_sequences for row in reports),
             "Client active limit must equal native configured max_num_seqs")
    _require(active_sequences <= result["largest_supported_sequences"], "Active concurrency exceeds KV capacity")
    if require_maximum:
        _require(active_sequences == result["recommended_max_num_seqs"],
                 "Engine must be configured at the largest capacity-checked concurrency within its explicit ceiling")
    return result


def validate_request_capacity(prompt_ids, max_tokens, *, context_length=CONTRACT_MAX_MODEL_LEN):
    """Phase-2 prefixes count as prompt; never grant another full 16K budget."""
    _integer(context_length, "context_length")
    _require(type(prompt_ids) in (list, tuple) and len(prompt_ids) >= 1, "Nonempty tokenized prompt required")
    _require(all(type(x) is int and x >= 0 for x in prompt_ids), "Prompt token IDs must be nonnegative integers")
    _integer(max_tokens, "max_tokens")
    _require(len(prompt_ids) + max_tokens <= context_length, "Prompt plus output budget exceeds capacity-checked context")
    return {"prompt_tokens": len(prompt_ids), "max_tokens": max_tokens,
            "maximum_total_tokens": len(prompt_ids) + max_tokens}


def declared_structure(*, base="qwen3-14b-base", num_layers=40, hidden_size=5120,
                       band_start=12, band_end=24):
    """The existing trainer's exact FLOP declaration, no new architecture rule."""
    _integer(num_layers, "num_layers"); _integer(hidden_size, "hidden_size")
    _integer(band_start, "band_start", 0); _integer(band_end, "band_end")
    _require(type(base) is str and base, "Base name is required")
    _require(0 <= band_start < band_end <= num_layers and 2 * (band_end-band_start) <= num_layers,
             "Repeated band must be nonempty and at most half the stack")
    deep = {"prefix": [0, band_end], "loop": [band_start, band_end]}
    if band_end < num_layers:
        deep["suffix"] = [band_end, num_layers]
    return {"schema": "looped_qwen_base.arch/v1", "base": base,
            "depths": {"1": {"prefix": [0, num_layers]}, "2": deep},
            "extra_modules": [{"name": "continue_head", "matmul_params": hidden_size,
                               "per": "token", "depths": [1, 2],
                               "notes": "Adaptive policy head; forced-native mode bypasses it."}],
            "notes": "Original shared-band sparse-subsequence repeat; second-pass context is selected-token subset, conservatively charged at context multiplier one. Depths index the input positions producing logits."}
