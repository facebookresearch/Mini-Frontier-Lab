"""Pinned-vLLM dense adapter using original shared-band re-entry.

Only native Qwen3 and vLLM APIs are imported. Extra Attention instances own
native paged KV allocations; projection, normalization and MLP modules remain
the exact same objects as the first pass. Sampling is entirely external.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from torch import nn
import vllm
from safetensors import safe_open
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

from .execution import execute_band
from .runtime_binding import RuntimeBinding
from .trace_state import DepthTraceState


def _validate_config(cfg):
    if vllm.__version__ != "0.32.0":
        raise RuntimeError("This source-reviewed adapter requires vLLM 0.32.0")
    if getattr(cfg, "use_v2_model_runner", False):
        raise ValueError("Set VLLM_USE_V2_MODEL_RUNNER=0 before engine construction")
    mc, pc, cc = cfg.model_config, cfg.parallel_config, cfg.cache_config
    if mc.hf_config.model_type != "qwen3" or not mc.enforce_eager:
        raise ValueError("Dense Qwen3 with enforce_eager=True is required")
    if cfg.quant_config is not None or getattr(cfg, "lora_config", None) is not None:
        raise ValueError("This initial adapter accepts full unquantized native weights only")
    for name in ("pipeline_parallel_size", "data_parallel_size", "decode_context_parallel_size",
                 "prefill_context_parallel_size"):
        if getattr(pc, name, 1) != 1:
            raise ValueError("Only tensor parallelism is supported: " + name)
    if getattr(pc, "enable_dbo", False):
        raise ValueError("Dual batch overlap is unsupported")
    if getattr(cfg, "speculative_config", None) is not None:
        raise ValueError("Speculative execution is unsupported")
    if getattr(cfg, "weight_transfer_config", None) is not None:
        raise ValueError("Live weight transfer/reload is unsupported; start a fresh engine")
    if getattr(cfg, "kv_transfer_config", None) is not None:
        raise ValueError("External KV import/transfer is unsupported")
    if getattr(cfg.scheduler_config, "async_scheduling", False):
        raise ValueError("Set async_scheduling=False for request-aligned depth traces")
    if cc.enable_prefix_caching or cc.sliding_window is not None:
        raise ValueError("Disable prefix caching and sliding-window attention")
    if cc.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("Use native BF16/auto KV caches; quantized KV is unsupported")
    if mc.dtype != torch.bfloat16:
        raise ValueError("The frozen starter serving contract uses bfloat16")
    if getattr(mc.hf_config, "use_sliding_window", False):
        raise ValueError("Model-config sliding windows are unsupported")
    if getattr(mc.hf_config, "dual_chunk_attention_config", None) is not None:
        raise ValueError("Dual-chunk attention is unsupported")
    if getattr(mc, "is_multimodal_model", False):
        raise ValueError("This adapter serves text only")


def _read_loop_config(root, layers):
    with (root / "loop_config.json").open() as f:
        config = json.load(f)
    required = {"band_start", "band_end", "max_depth", "threshold", "initial_continue_bias", "schema"}
    if set(config) != required or config["schema"] != "looped-qwen.simple-band/v1":
        raise ValueError("Unsupported or incomplete loop_config.json")
    a, b = config["band_start"], config["band_end"]
    if (type(a) is not int or type(b) is not int or not 0 <= a < b <= layers
            or b-a > layers/2 or type(config["max_depth"]) is not int or config["max_depth"] != 2):
        raise ValueError("Loop must be a nonempty shared band within the 1.5x block budget")
    if any(type(config[n]) not in (int, float) or not math.isfinite(config[n])
           for n in ("threshold", "initial_continue_bias")):
        raise ValueError("Loop thresholds must be finite numbers")
    return config


def _clone_with_independent_attention(layer, *, cache_config, prefix):
    # Shallow module copies deliberately share learned projection/MLP/norm
    # modules. Only the parameter-free Attention/cache implementation is new.
    result = copy.copy(layer)
    result._modules = layer._modules.copy()
    attn = copy.copy(layer.self_attn)
    attn._modules = layer.self_attn._modules.copy()
    old = layer.self_attn.attn
    if old.attn_backend.get_name() != "FLASH_ATTN" or old.sliding_window is not None:
        raise ValueError("Set attention backend to FLASH_ATTN with full causal attention")
    attn.attn = Attention(
        attn.num_heads, attn.head_dim, attn.scaling,
        num_kv_heads=attn.num_kv_heads, cache_config=cache_config,
        quant_config=None, prefix=prefix, attn_backend=old.attn_backend)
    result.self_attn = attn
    return result


class QwenDenseAdaptiveDepthForCausalLM(Qwen3ForCausalLM):
    """Native forced depth one; selected-only shared-band depth two.

    Initial implementation is deliberately eager and TP-only. It rejects
    unsupported cache/scheduler modes rather than reporting an invented trace.
    """

    def __init__(self, *, vllm_config, prefix=""):
        _validate_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._artifact_root = Path(vllm_config.model_config.model)
        if not self._artifact_root.is_dir():
            raise ValueError("Pass a local verified normalized HF artifact directory")
        config = _read_loop_config(self._artifact_root, len(self.model.layers))
        self.band_start, self.band_end = config["band_start"], config["band_end"]
        self.depth_threshold = float(config["threshold"])
        self.continue_head = nn.Linear(self.config.hidden_size, 1, bias=True,
                                       dtype=vllm_config.model_config.dtype)
        with torch.no_grad():
            self.continue_head.weight.zero_()
            self.continue_head.bias.fill_(float(config["initial_continue_bias"]))
        self.loop_layers = nn.ModuleList([
            _clone_with_independent_attention(
                self.model.layers[i], cache_config=vllm_config.cache_config,
                prefix=((prefix + ".") if prefix else "") + f"loop_layers.{i}.self_attn.attn")
            for i in range(self.band_start, self.band_end)])
        self.loop_attention_names = tuple(layer.self_attn.attn.layer_name for layer in self.loop_layers)
        self._first_attention_name = self.model.layers[0].self_attn.attn.layer_name
        options = getattr(self.config, "qwen_dense_depth", {})
        alternate = (getattr(vllm_config, "additional_config", None) or {}).get("qwen_dense_depth", {})
        if options and alternate and options != alternate:
            raise ValueError("Conflicting HF and additional depth runtime overrides")
        options = options or alternate
        if type(options) is not dict:
            raise ValueError("qwen_dense_depth runtime overrides must be a JSON object")
        if set(options) - {"mode", "max_trace_records"}:
            raise ValueError("Unknown qwen_dense_depth serving option")
        self.depth_trace_state = DepthTraceState(
            mode=options.get("mode", "adaptive"),
            collect_records=get_tensor_model_parallel_rank() == 0,
            max_records=options.get("max_trace_records", 2_000_000),
            max_positions=int(vllm_config.model_config.max_model_len))
        self._depth_runtime = None
        self._depth_capacity_verified = False
        # Parameter sharing must remain literal, not a second copied model.
        for native, extra in zip(self.model.layers[self.band_start:self.band_end], self.loop_layers):
            left, right = dict(native.named_parameters()), dict(extra.named_parameters())
            if left.keys() != right.keys() or any(left[k] is not right[k] for k in left):
                raise RuntimeError("Second-pass band unexpectedly duplicated learned parameters")

    @property
    def block_size(self):
        # The backend resolves this after model construction. Never guess the
        # address stride from an early pre-allocation CacheConfig value.
        value = self.vllm_config.cache_config.block_size
        if type(value) is not int or value <= 0:
            raise RuntimeError("Native cache block size has not been resolved")
        return value

    def check_selection_consensus(self, selected):
        group = get_tp_group()
        if group.world_size > 1:
            votes = selected.to(torch.int32)
            torch.distributed.all_reduce(votes, group=group.device_group)
            if not torch.all((votes == 0) | (votes == group.world_size)):
                raise RuntimeError("Tensor-parallel ranks selected different depth branches")

    def install_depth_runtime(self, model_runner):
        if self._depth_runtime is None:
            self._depth_runtime = RuntimeBinding(model_runner, self.depth_trace_state)
        elif self._depth_runtime.runner is not model_runner:
            raise RuntimeError("Cannot bind one model to another runner")
        return {"binding": "GPUModelRunner._update_states/vllm-0.32.0",
                "native_preemption_recompute_supported": False,
                "extra_attention_caches": len(self.loop_attention_names)}

    def reset_depth_cache_state(self, *, expected_epoch):
        if self._depth_runtime is None:
            raise RuntimeError("Install the named worker extension before switching modes")
        return self._depth_runtime.reset(expected_epoch=expected_epoch)

    def verify_native_cache_capacity(self):
        """Require enough allocated pages to avoid native recompute preemption.

        All attention layers have the same full-attention spec in this adapter.
        The native allocator shares page indices, not KV tensors, across them.
        Reserving max_model_len for every admitted request is conservative but
        makes the unsupported-preemption boundary explicit and enforceable.
        """
        if self._depth_capacity_verified:
            return
        cache = self._depth_runtime.runner.kv_cache_config
        if len(cache.kv_cache_groups) != 1:
            raise RuntimeError("Initial dense adapter requires one full-attention KV cache group")
        group_size = cache.kv_cache_groups[0].kv_cache_spec.block_size
        kernel_sizes = self._depth_runtime.runner._kernel_block_sizes
        if group_size != self.block_size or list(kernel_sizes) != [self.block_size]:
            raise RuntimeError("KV manager, group and attention-kernel block sizes must agree")
        names = set(cache.kv_cache_groups[0].layer_names)
        required_names = set(self.loop_attention_names) | {
            layer.self_attn.attn.layer_name for layer in self.model.layers}
        if names != required_names:
            raise RuntimeError("Native KV cache group does not exactly cover first and second passes")
        capacity = int(cache.num_blocks) - 1  # vLLM reserves the null/padding block.
        max_len = int(self.vllm_config.model_config.max_model_len)
        max_sequences = int(self.vllm_config.scheduler_config.max_num_seqs)
        needed = max_sequences * ((max_len + self.block_size - 1)//self.block_size)
        if capacity < needed:
            raise RuntimeError(f"Native KV has {capacity} usable blocks, needs {needed} for no-preemption serving; lower max_num_seqs")
        self._depth_capacity_verified = True

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        root = self._artifact_root / "loop"
        with (root / "model.safetensors.index.json").open() as f:
            mapping = json.load(f)["weight_map"]
        if set(mapping) != {"weight", "bias"}:
            raise ValueError("Loop artifact must contain exactly continue-head weight and bias")
        for name, target in self.continue_head.named_parameters():
            filename = mapping[name]
            if type(filename) is not str or Path(filename).name != filename:
                raise ValueError("Loop index must reference a direct local safetensor file")
            with safe_open(root / filename, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
            if tuple(tensor.shape) != tuple(target.shape) or not torch.isfinite(tensor).all():
                raise ValueError("Invalid learned continue-head tensor: " + name)
            with torch.no_grad():
                target.copy_(tensor.to(device=target.device, dtype=target.dtype))
            loaded.add("continue_head." + name)
        return loaded

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError("Pipeline-parallel intermediate tensors are unsupported")
        context = get_forward_context()
        if context.attn_metadata is None or (
                self._depth_runtime is not None and self._depth_runtime.is_profiling):
            # Native profiling needs the worst-case all-deep activation path;
            # Attention itself fills dummy outputs and does not write a real KV.
            return execute_band(self, input_ids, positions, context=context,
                                inputs_embeds=inputs_embeds, profiling=True)[0]
        if self._depth_runtime is None:
            raise RuntimeError("Call the named qwen_dense_depth_install RPC before the first request")
        self.verify_native_cache_capacity()
        if type(context.attn_metadata) is not dict:
            raise ValueError("Only ordinary eager forward metadata is supported")
        metadata = context.attn_metadata[self._first_attention_name]
        if not isinstance(metadata, FlashAttentionMetadata):
            raise ValueError("Expected pinned FLASH_ATTN metadata")
        batch = self._depth_runtime.begin(metadata, positions)
        try:
            if self.depth_trace_state.mode == "off":
                hidden = super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
                selected_depths = executed_depths = [1] * len(batch.positions)
            else:
                hidden, selected_depths, executed_depths = execute_band(
                    self, input_ids, positions, context=context, batch=batch, inputs_embeds=inputs_embeds)
            self._depth_runtime.commit(batch, selected_depths=selected_depths,
                                       executed_depths=executed_depths)
            return hidden
        except Exception as exc:
            self._depth_runtime.fail(batch, "Model forward failed: " + type(exc).__name__)
            raise
