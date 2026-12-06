# A second research run's prospective9B additions: preserve fixed range tensors and observe actual backend dtypes.
# fp8 (dense FP8 RL research, 2026-10-22): Qwen3.5 support helpers for
# verl FP8 rollout and per-refit QKV (KV-cache) scale recalibration in vLLM 0.17.
import json
import logging
import math
import os
import time

logger = logging.getLogger(__name__)

QWEN35_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe")


def qwen35_fp8_ignored_layers(hf_config) -> list[str]:
    """HF-named modules left in BF16, mirroring Qwen/Qwen3.5-*-FP8 modules_to_not_convert.

    in_proj_a/in_proj_b have only num_v_heads (32) output rows and cannot be
    128x128 block-quantized; conv1d, embeddings, lm_head and the unused vision
    tower stay BF16 as in the official FP8 checkpoints.
    """
    if getattr(hf_config, "model_type", None) not in QWEN35_MODEL_TYPES:
        return []
    text = getattr(hf_config, "text_config", None) or hf_config
    out = []
    for i, kind in enumerate(text.layer_types):
        if kind == "linear_attention":
            for m in ("conv1d", "in_proj_a", "in_proj_b"):
                out.append(f"model.language_model.layers.{i}.linear_attn.{m}")
    vision = getattr(hf_config, "vision_config", None)
    if vision is not None:
        for b in range(vision.depth):
            for m in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
                out.append(f"model.visual.blocks.{b}.{m}")
        out += ["model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2"]
    return out


def _log_row(row: dict) -> None:
    d = os.environ.get("FP8OPUS_SCALE_LOG_DIR")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"kvscale_pid{os.getpid()}.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps({"unix": time.time(), **row}) + "\n")


def _attention_layers(model_runner):
    from vllm.model_executor.layers.attention.attention import Attention

    ctx = model_runner.compilation_config.static_forward_context
    return [(name, m) for name, m in ctx.items() if isinstance(m, Attention)]


def kv_recalibration_enabled(model_runner) -> bool:
    cache = model_runner.vllm_config.cache_config
    return bool(cache.calculate_kv_scales) and str(cache.cache_dtype).startswith("fp8") and (
        os.environ.get("FP8OPUS_KV_RECAL", "1") == "1"
    )


def reset_kv_scales_after_refit(model_runner) -> None:
    """Arm inference-side QKV recalibration for the first forward after a full refit.

    Both flags are required in vLLM 0.17: Attention.calculate_kv_scales makes the
    layer compute max|q,k,v| / {Q,K,V}_SCALE_CONSTANT on its next forward, and
    GPUModelRunner.calculate_kv_scales forces that forward to run without CUDA
    graphs (maybe_calc_kv_scales is not a piecewise split op, so a graph replay
    would skip it). wake_up(kv_cache) separately resets K/V scales to 1.0.
    """
    _record_refitted_linear_storage(model_runner)
    epoch = getattr(model_runner, "_astra_observation_epoch", 0) + 1
    model_runner._astra_observation_epoch = epoch
    for _, layer in _attention_layers(model_runner):
        layer._astra_observation_epoch = epoch
        _observe_backend(layer)
    if not kv_recalibration_enabled(model_runner):
        return
    epoch = getattr(model_runner, "_fp8opus_refit_epoch", 0) + 1
    model_runner._fp8opus_refit_epoch = epoch
    layers = _attention_layers(model_runner)
    if not layers:
        raise RuntimeError("fp8opus: FP8 KV recalibration requested but no Attention layers found")
    stale = [n for n, m in layers if getattr(m, "_fp8opus_epoch", 0) and m.calculate_kv_scales]
    before = {}
    for name, m in layers:
        before[name] = [float(m._q_scale.item()), float(m._k_scale.item()), float(m._v_scale.item())]
        m._fp8opus_epoch = epoch
        m.calculate_kv_scales = True
    model_runner.calculate_kv_scales = True
    _log_row(
        {
            "event": "reset_after_refit",
            "epoch": epoch,
            "n_attention_layers": len(layers),
            "previous_reset_never_consumed": stale,
            "scales_before": before,
        }
    )


def install_calibration_observer() -> None:
    from vllm.model_executor.layers.attention.attention import Attention

    if getattr(Attention, "_fp8opus_observed", False):
        return
    original_init = Attention.__init__
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Fixed range constants are not dynamic Q/K/V scales. Preserve the SAME
        # tensor/value/device, exposing it to native level2 named-buffer custody.
        for name in ("q_range", "k_range", "v_range"):
            if name not in self._buffers:
                tensor = getattr(self, name)
                delattr(self, name)
                self.register_buffer(name, tensor, persistent=False)
    Attention.__init__ = initialize
    original = Attention.calc_kv_scales

    def observed(self, query, key, value):
        original(self, query, key, value)
        q, k, v = float(self._q_scale_float), float(self._k_scale_float), float(self._v_scale_float)
        if not all(math.isfinite(x) and x > 0 for x in (q, k, v)):
            raise RuntimeError(f"fp8opus: nonfinite/nonpositive QKV scale {self.layer_name}: {(q, k, v)}")
        _log_row(
            {
                "event": "calibrated",
                "layer": self.layer_name,
                "epoch": getattr(self, "_fp8opus_epoch", 0),
                "qkv_scales": [q, k, v],
                "absmax_qkv": [q * float(self.q_range), k * float(self.k_range), v * float(self.v_range)],
                "num_tokens": int(query.shape[0]),
                "fixed_range_values": [float(self.q_range),float(self.k_range),float(self.v_range)],
            }
        )

    Attention.calc_kv_scales = observed
    Attention._fp8opus_observed = True


def _observe_backend(layer):
    import hashlib, inspect
    from pathlib import Path
    cls = type(layer.impl)
    if getattr(cls, "_astra_dtype_observer", False):
        return
    original = cls.forward
    source = Path(inspect.getsourcefile(cls))
    metadata = {"implementation": cls.__module__ + "." + cls.__name__,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    def forward(impl, layer, query, key, value, kv_cache, *args, **kwargs):
        epoch = getattr(layer, "_astra_observation_epoch", 0)
        if getattr(impl, "_astra_dtype_epoch", -1) != epoch:
            impl._astra_dtype_epoch = epoch
            _log_row({"event": "actual_attention_inputs", "layer": layer.layer_name,
                      "refit_epoch": epoch, "query_dtype": str(query.dtype),
                      "key_dtype": str(getattr(key, "dtype", None)),
                      "value_dtype": str(getattr(value, "dtype", None)),
                      "cache_dtype": str(getattr(kv_cache, "dtype", None)),
                      "query_quant_configured": getattr(layer, "query_quant", None) is not None,
                      **metadata})
        return original(impl, layer, query, key, value, kv_cache, *args, **kwargs)
    cls.forward = forward
    cls._astra_dtype_observer = True


def _record_refitted_linear_storage(model_runner):
    from collections import Counter
    rows = []
    for name, module in model_runner.model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is None or not hasattr(module, "weight"):
            continue
        weight = module.weight
        op = getattr(method, "w8a8_block_fp8_linear", None)
        backend = getattr(op, "w8a8_blockscale_op", None)
        scale = getattr(module, "weight_scale_inv", getattr(module, "weight_scale", None))
        rows.append({"layer": name, "weight_dtype": str(weight.dtype), "weight_shape": list(weight.shape),
                     "method": type(method).__module__ + "." + type(method).__name__,
                     "scale_dtype": str(getattr(scale, "dtype", None)),
                     "scale_shape": list(scale.shape) if scale is not None else None,
                     "selected_fallback_backend": getattr(backend, "__name__", None),
                     "deep_gemm_available_for_op": getattr(op, "is_deep_gemm_supported", None)})
    _log_row({"event": "refitted_linear_storage", "next_refit_epoch": getattr(model_runner, "_astra_observation_epoch", 0)+1,
              "scope": "Actual weight/scale storage and selected kernel object; not a per-operation GPU trace",
              "weight_dtype_counts": dict(Counter(r["weight_dtype"] for r in rows)), "layers": rows})
