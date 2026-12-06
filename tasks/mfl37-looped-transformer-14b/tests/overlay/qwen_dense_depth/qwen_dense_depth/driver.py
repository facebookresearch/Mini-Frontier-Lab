"""Data-only driver configuration and generated-token trace alignment.

This module never generates or grades text. In particular, all sampler values,
stop tokens, RNG seeds and budget forcing stay with the frozen evaluator.
"""
from __future__ import annotations

import json
import os

from . import MODEL_CLASS
from .trace_rpc import WORKER_EXTENSION_CLS


WORKER_CLS = "qwen_dense_depth.worker.QwenDenseDepthWorker"


def configure_runtime_environment():
    """Call before creating any engine; explicit pinned runtime selections."""
    settings = {"VLLM_USE_V2_MODEL_RUNNER": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    os.environ.update(settings)
    return settings


def model_overrides(mode="adaptive", *, max_trace_records=2_000_000):
    if mode not in ("off", "deep", "adaptive", "replay"):
        raise ValueError("Unsupported depth mode")
    if type(max_trace_records) is not int or max_trace_records <= 0:
        raise ValueError("max_trace_records must be a positive integer")
    return {"architectures": [MODEL_CLASS], "qwen_dense_depth": {
        "mode": mode, "max_trace_records": max_trace_records}}


def engine_options(mode="adaptive", *, max_trace_records=2_000_000):
    """Add these to LLM(model=..., tensor_parallel_size=..., ...)."""
    return {"hf_overrides": model_overrides(mode, max_trace_records=max_trace_records),
            "worker_cls": WORKER_CLS, "worker_extension_cls": WORKER_EXTENSION_CLS,
            "enforce_eager": True, "async_scheduling": False,
            "enable_prefix_caching": False, "attention_config": {"backend": "FLASH_ATTN"},
            "dtype": "bfloat16", "kv_cache_dtype": "auto", "generation_config": "vllm",
            "max_num_seqs": 4, "max_num_batched_tokens": 1024, "enable_chunked_prefill": True}


def server_extra_flags():
    # --hf-overrides and --no-enable-prefix-caching are passed by gen_qwen.py.
    return ["--worker-cls", WORKER_CLS, "--worker-extension-cls", WORKER_EXTENSION_CLS,
            "--enforce-eager", "--no-async-scheduling", "--attention-backend", "FLASH_ATTN",
            "--dtype", "bfloat16", "--kv-cache-dtype", "auto",
            "--max-num-batched-tokens", "1024", "--enable-chunked-prefill"]


def generated_depths(worker_reports, *, request_id, prompt_tokens, generated_tokens):
    """Align completed forward observations to a caller-verified response.

    Pass the exact native request ID and counts from the grader's output, not
    guesses based on response text. The final sampled token is not itself a
    model input. Worker retirement can lag the final response by one native
    scheduler tick; this helper checks execution coverage directly and never
    upgrades the worker's retired/active phase into a successful-answer claim.
    Forced headers replayed as prompt input need their own explicit alignment.
    """
    if type(prompt_tokens) is not int or prompt_tokens < 1 or type(generated_tokens) is not int or generated_tokens < 1:
        raise ValueError("Positive prompt/generated token counts are required")
    collectors = [x for x in worker_reports if x.get("collect_records") is True]
    if len(collectors) != 1:
        raise ValueError("Exactly one TP worker must provide stored trace records")
    report = collectors[0]
    if report.get("engine_error") is not None:
        raise RuntimeError("Depth engine is poisoned")
    request = report["requests"][request_id]
    if request["prompt_tokens"] != prompt_tokens or request["validation_error"] is not None:
        raise ValueError("Response and worker trace disagree or execution failed")
    expected_inputs = prompt_tokens + generated_tokens - 1
    records = request["records"]
    if request["seen_inputs"] != expected_inputs or len(records) != expected_inputs:
        raise ValueError("Trace lacks the exact complete input coverage for this response")
    depths = []
    for position, row in enumerate(records):
        if (row["request_id"] != request_id or row["input_position"] != position
                or row["prediction_position"] != position+1
                or row["selected_depth"] != row["executed_depth"] or row["depth"] != row["executed_depth"]
                or row["depth"] not in (1, 2)):
            raise ValueError("Trace contains an invalid/misaligned execution observation")
        relative = position+1-prompt_tokens
        if relative >= 0:
            if row["generated_position"] != relative:
                raise ValueError("Generated-token trace alignment differs from prompt length")
            depths.append(row["depth"])
    if len(depths) != generated_tokens:
        raise ValueError("Generated trace length differs from actual sampled token count")
    return {"request_id": request_id, "depths": depths,
            "alignment": "last prompt input predicts first generated token",
            "source_worker_phase": request["phase"],
            "meaning": "executed model depth; answer completion/correctness remains with caller"}

