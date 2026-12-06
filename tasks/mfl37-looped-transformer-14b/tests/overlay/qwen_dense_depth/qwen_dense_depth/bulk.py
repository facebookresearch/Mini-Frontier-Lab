"""Bounded in-process decoding and explicit-plan replay for vLLM 0.32.0.

No grading, sampler tuning, model selection, hidden-data access, or resource
creation belongs here. Each session exclusively owns one TP1 LLM. Results are
streamed; callers that retain every result also own that memory.
"""
from __future__ import annotations
from array import array
import base64
import gc
import hashlib
import math
import os
from pathlib import Path
import time
import uuid

from .driver import configure_runtime_environment, engine_options
from .trace_rpc import call_depth_rpc, switch_depth_mode
from .bulk_capacity import capacity_plan, require_capacity, validate_request_capacity

CONTRACT_SAMPLER = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
CONTRACT_STOP_IDS = (151645, 151643)
FORCING_HEADER = "\n</think>\n\n"
CONTEXT = 20480


def require(value, message):
    if not value:
        raise ValueError(message)


def ids(value, name):
    require(isinstance(value, (list, tuple, array, bytes, bytearray)), name + " must be token/depth sequence")
    result = list(value)
    require(all(type(x) is int and x >= 0 for x in result), name + " contains invalid integers")
    return result


def depths(value, name):
    result = ids(value, name)
    require(all(x in (1, 2) for x in result), name + " must contain only depths1or2")
    return result


def _collector(reports):
    require(isinstance(reports, (list, tuple)) and len(reports) == 1,
            "Bulk helper requires exactly one TP1 worker report")
    row = reports[0]
    require(row.get("worker_rank") == 0 and row.get("collect_records") is True,
            "Bulk helper requires the rank-zero trace collector")
    require(row.get("engine_error") is None and row.get("pending_mode") is None,
            "Depth engine is poisoned or switching")
    return row


def _arrays(row, expected_inputs):
    require(row.get("validation_error") is None and row.get("depth_encoding") == "uint8-base64",
            "Invalid compact trace")
    require(row.get("input_start") == 0 and row.get("input_stop") == expected_inputs
            and row.get("seen_inputs") == expected_inputs, "Compact trace lacks exact input coverage")
    values = []
    for name in ("selected_depths_b64", "executed_depths_b64"):
        raw = base64.b64decode(row[name], validate=True)
        require(len(raw) == expected_inputs and all(x in (1, 2) for x in raw),
                "Compact depth array length or values differ")
        values.append(array("B", raw))
    require(values[0] == values[1], "Selected and physically executed depths disagree")
    return values


def _request_trace(report, native_id):
    row = report["requests"][native_id]
    require(row.get("request_id", native_id) == native_id, "Compact trace request identity differs")
    return {**row, "request_id": native_id}


def _fingerprint(row):
    return (row["request_id"], row["cache_epoch"], row["prompt_tokens"], row["seen_inputs"],
            hashlib.sha256(base64.b64decode(row["selected_depths_b64"], validate=True)
                           + base64.b64decode(row["executed_depths_b64"], validate=True)).hexdigest())


def _logprob(mapping, token):
    require(isinstance(mapping, dict) and token in mapping, "Missing actual target-token log probability")
    value = mapping[token]
    value = value.logprob if hasattr(value, "logprob") else value
    require(type(value) in (int, float) and math.isfinite(value), "Target log probability is nonfinite")
    return float(value)


def _sampled(output, generated):
    values = output.logprobs
    require(isinstance(values, (list, tuple)) and len(values) == len(generated),
            "Sampled-token log probability coverage differs")
    return array("d", (_logprob(row, token) for row, token in zip(values, generated)))


def _shutdown(llm):
    core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    close = getattr(core, "shutdown", None)
    require(callable(close), "Pinned engine lacks explicit engine_core.shutdown; do not reload")
    close()


class BulkDepthSession:
    """One exclusively owned engine. Construct through create_session in production."""
    def __init__(self, llm, *, mode, capacity_receipt, sampling_params_factory,
                 max_num_batched_tokens, rpc=call_depth_rpc, switch=switch_depth_mode):
        self.llm, self.mode, self.capacity_receipt = llm, mode, capacity_receipt
        self.concurrency = capacity_receipt["concurrency"]
        self.max_model_len = capacity_receipt["max_model_len"]
        self.max_num_batched_tokens = max_num_batched_tokens
        self.params = sampling_params_factory
        self.rpc, self.switch = rpc, switch
        self.last_run_stats = None
        self._busy = False
        self._closed = False
        self._serial = 0
        self._nonce = uuid.uuid4().hex

    def close(self):
        if not self._closed:
            require(not self._busy, "Finish or close the result iterator before closing the engine")
            _shutdown(self.llm)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def create_session(artifact, *, mode="adaptive", max_model_len=CONTEXT,
                   sequence_ceiling=64, gpu_memory_utilization=0.90,
                   max_initializations=3, engine_factory=None, sampling_params_factory=None):
    """Profile actual pages, then reload on the same GPU until concurrency is fixed.

    No requests are submitted to probe engines. Each replaced engine is shut
    down explicitly. A capacity cycle, unsupported cleanup or nonconvergence
    stops; it never silently uses a lower concurrency or bypasses the guard.
    Replay uses the honesty contract's one request and4096-tokenprefillchunks.
    """
    require(mode in ("adaptive", "deep", "off", "replay"), "Unknown mode")
    require(max_model_len == CONTEXT, "This packet reserves exactly20480positions")
    require(type(sequence_ceiling) is int and 1 <= sequence_ceiling <= 256, "Invalid initialization ceiling")
    if mode == "replay":
        require(sequence_ceiling == 1, "Honesty replay is exclusive: sequence_ceiling must be1")
    require(type(max_initializations) is int and 1 <= max_initializations <= 8, "Invalid profiling bound")
    require(type(gpu_memory_utilization) in (int, float) and 0 < gpu_memory_utilization < 1,
            "Invalid GPU memory fraction")
    artifact = Path(artifact).resolve()
    require(artifact.is_dir() and (artifact / "config.json").is_file(), "Use a verified local artifact")
    configure_runtime_environment()
    os.environ["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"] = "1"
    if engine_factory is None or sampling_params_factory is None:
        import vllm
        require(vllm.__version__ == "0.32.0", "Pinned vLLM0.32.0 required")
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from . import register
        register()
        engine_factory = LLM if engine_factory is None else engine_factory
        if sampling_params_factory is None:
            def sampling_params_factory(**kwargs):
                return SamplingParams(output_kind=RequestOutputKind.FINAL_ONLY, **kwargs)
    candidate = sequence_ceiling
    attempts, tried = [], set()
    batch_tokens = 4096 if mode == "replay" else 1024
    for _ in range(max_initializations):
        require(candidate not in tried, "Native capacity negotiation cycled; no serving permitted")
        tried.add(candidate)
        options = engine_options(mode, max_trace_records=sequence_ceiling * CONTEXT)
        options.update(max_num_seqs=candidate, max_num_batched_tokens=batch_tokens)
        llm = engine_factory(model=str(artifact), tensor_parallel_size=1,
                             max_model_len=CONTEXT, gpu_memory_utilization=gpu_memory_utilization,
                             logprobs_mode="raw_logprobs", **options)
        accepted = False
        try:
            status = _collector(call_depth_rpc(llm, "install"))
            require(status["record_count"] == 0 and status["request_count"] == 0,
                    "Probe engine already contains trace history")
            reports = call_depth_rpc(llm, "capacity", verify=False, sequence_ceiling=sequence_ceiling)
            plan = capacity_plan(reports)
            attempts.append({"configured_concurrency": candidate, "reports": reports, "plan": plan})
            target = plan["recommended_max_num_seqs"]
            if candidate == target:
                final = call_depth_rpc(llm, "capacity", verify=True, sequence_ceiling=sequence_ceiling)
                checked = require_capacity(final, active_sequences=candidate)
                receipt = {"schema": "looped-qwen/bulk-capacity-receipt/v1", "concurrency": candidate,
                           "max_model_len": CONTEXT, "native_capacity_checked": True,
                           "preemption_supported": False, "sequence_ceiling": sequence_ceiling,
                           "ceiling_limits_maximum": checked["ceiling_limits_maximum"],
                           "physical_capacity_maximum": checked["largest_supported_sequences"],
                           "max_num_batched_tokens": batch_tokens,
                           "initializations": attempts, "final_reports": final,
                           "requests_submitted_during_negotiation": 0}
                accepted = True
                return BulkDepthSession(llm, mode=mode, capacity_receipt=receipt,
                                        sampling_params_factory=sampling_params_factory,
                                        max_num_batched_tokens=batch_tokens)
            candidate = target
        finally:
            if not accepted:
                _shutdown(llm)
                del llm
                gc.collect()
    raise RuntimeError("Native capacity negotiation did not converge within its fixed initialization bound")


def _request(row, replay=False):
    require(isinstance(row, dict) and type(row.get("key")) is str and row["key"], "Request needs a nonempty key")
    prompt = ids(row["prompt_ids"], "prompt_ids")
    seed = row.get("seed", 0 if replay else None)
    require(type(seed) is int and 0 <= seed < 2**63, "Seed must be an unsigned63-bitinteger")
    if not replay:
        maximum = row.get("max_tokens")
        validate_request_capacity(prompt, maximum)
        phase = row.get("phase", "phase1")
        require(phase in ("phase1", "phase2"), "Unknown decode phase")
        if phase == "phase1":
            counts = {"original_prompt_tokens": len(prompt), "forced_prefix_tokens": 0,
                      "forcing_header_tokens": 0}
            require(all(row.get(key, value) == value and type(row.get(key, value)) is int
                        for key, value in counts.items()), "Plain prompt count metadata differs")
        else:
            counts = {key: row.get(key) for key in ("original_prompt_tokens", "forced_prefix_tokens", "forcing_header_tokens")}
            require(all(type(value) is int and value > 0 for value in counts.values())
                    and sum(counts.values()) == len(prompt), "Phase2 prompt counts must partition the actual input")
        return {**row, **counts, "phase": phase, "prompt_ids": prompt, "seed": seed, "max_tokens": maximum}
    generated = ids(row["generated_ids"], "generated_ids")
    require(generated, "Replay needs at least one generated target")
    prefix_plan = depths(row["prompt_depths"], "prompt_depths")
    generated_plan = depths(row["generated_depths"], "generated_depths")
    require(len(prefix_plan) == len(prompt) - 1 and len(generated_plan) == len(generated),
            "Replay requires every prompt-only and generated-prediction depth")
    teacher_prompt = prompt + generated[:-1]
    validate_request_capacity(teacher_prompt, 1)
    return {**row, "prompt_ids": teacher_prompt, "original_prompt_ids": prompt,
            "generated_ids": generated, "seed": seed, "max_tokens": 1,
            "replay_depths": prefix_plan + generated_plan}


def _result(row, request_output, compact, replay):
    require(list(request_output.prompt_token_ids) == row["prompt_ids"], "Native prompt IDs differ")
    require(len(request_output.outputs) == 1, "Only n=1 is supported")
    output = request_output.outputs[0]
    sampled_ids = ids(output.token_ids, "native generated IDs")
    require(1 <= len(sampled_ids) <= row["max_tokens"], "Native generated count outside request budget")
    require(compact["prompt_tokens"] == len(row["prompt_ids"]), "Trace prompt boundary differs")
    expected_inputs = len(row["prompt_ids"]) + len(sampled_ids) - 1
    selected, executed = _arrays(compact, expected_inputs)
    if replay:
        require(len(sampled_ids) == 1 and list(executed) == row["replay_depths"], "Executed replay plan differs")
        original = row["original_prompt_ids"]
        targets = row["generated_ids"]
        prompt_probs = request_output.prompt_logprobs
        require(isinstance(prompt_probs, (list, tuple)) and len(prompt_probs) == len(row["prompt_ids"]),
                "Native prompt-logprob coverage differs")
        values = array("d", (_logprob(prompt_probs[len(original) + i], token)
                              for i, token in enumerate(targets[:-1])))
        require(isinstance(output.logprobs, (list, tuple)) and len(output.logprobs) == 1,
                "Missing named final-target logprob response")
        values.append(_logprob(output.logprobs[0], targets[-1]))
        offset = len(original) - 1
        return {"key": row["key"], "generated_ids": array("I", targets),
                "target_logprobs": values, "prompt_logprobs": values,
                "selected_depths": selected[offset:], "executed_depths": executed[offset:],
                "prompt_selected_depths": selected[:offset], "prompt_executed_depths": executed[:offset],
                "prompt_tokens": len(original), "prompt_only_prediction_count": offset,
                "input_position_start": offset, "prediction_position_start": len(original),
                "logprob_sources": {"prompt_logprob_targets": len(targets) - 1, "named_next_token_targets": 1},
                "auxiliary_executed_inputs": 0, "unused_sampled_ids": array("I", sampled_ids),
                "native_request_id": compact["request_id"], "cache_epoch": compact["cache_epoch"]}
    require(output.finish_reason in ("stop", "length"), "Native response aborted or has unknown finish reason")
    offset = len(row["prompt_ids"]) - 1
    return {"key": row["key"], "generated_ids": array("I", sampled_ids),
            "sampled_logprobs": _sampled(output, sampled_ids),
            "selected_depths": selected[offset:], "executed_depths": executed[offset:],
            "prompt_selected_depths": selected[:offset], "prompt_executed_depths": executed[:offset],
            "prompt_tokens": len(row["prompt_ids"]), "prefill_input_count": len(row["prompt_ids"]),
            "prompt_only_prediction_count": offset, "generated_position_count": len(sampled_ids),
            "input_position_start": offset, "prediction_position_start": len(row["prompt_ids"]),
            "finish_reason": output.finish_reason, "stop_reason": getattr(output, "stop_reason", None),
            "native_request_id": compact["request_id"], "cache_epoch": compact["cache_epoch"],
            "phase": row.get("phase", "phase1"), "original_prompt_tokens": row.get("original_prompt_tokens", len(row["prompt_ids"])),
            "prompt_position_counts": {"original_prompt_inputs": row.get("original_prompt_tokens", len(row["prompt_ids"])),
                "replayed_prefix_inputs": row.get("forced_prefix_tokens", 0),
                "forcing_header_inputs": row.get("forcing_header_tokens", 0)}}


def _run(session, requests, *, sampler, stop_token_ids, replay=False):
    require(isinstance(session, BulkDepthSession) and not session._closed and not session._busy,
            "Use an exclusively owned open session")
    require(session.capacity_receipt.get("native_capacity_checked") is True
            and session.capacity_receipt.get("preemption_supported") is False,
            "Submission requires the actual native no-preemption capacity receipt")
    require(session.mode == "replay" if replay else session.mode in ("off", "deep", "adaptive"),
            "Use a dedicated replay session for replay and a decode session for decoding")
    if replay:
        require(session.concurrency == 1 and session.max_num_batched_tokens == 4096,
                "Honesty replay requires exclusive one-at-a-time4096-tokenprefill")
    else:
        require(sampler == CONTRACT_SAMPLER and tuple(stop_token_ids) == CONTRACT_STOP_IDS,
                "Decode sampler/stops differ from the frozen contract")
    engine = session.llm.llm_engine
    require(engine.has_unfinished_requests() is False, "Engine already has unfinished requests")
    initial = _collector(session.rpc(session.llm, "status"))
    require(initial["request_count"] == 0 and initial["record_count"] == 0,
            "Clear prior trace histories through their verified lifecycle before a new call")
    source = iter(requests)
    active, pending, keys = {}, {}, set()
    exhausted = False
    session._busy = True
    started = time.perf_counter()
    stats = {"mode": session.mode, "requests_completed": 0, "generated_tokens": 0,
             "records_drained": 0, "capacity_concurrency": session.concurrency,
             "peak_trace_records": initial.get("high_water_record_count", 0),
             "peak_trace_storage_bytes": initial.get("high_water_compact_storage_bytes", 0),
             "prompt_only_positions": 0, "prefill_input_positions": 0,
             "depth_storage_measurement": "logical uint8 depth payload only; excludes Python/RPC/RSS overhead"}
    def observe(report):
        stats["peak_trace_records"] = max(stats["peak_trace_records"], report.get("high_water_record_count", report["record_count"]))
        stats["peak_trace_storage_bytes"] = max(stats["peak_trace_storage_bytes"], report.get("high_water_compact_storage_bytes", 0))
    try:
        while active or pending or not exhausted:
            # Completed requests retain their admission slots until actual
            # native retirement (or the checked idle reset) permits draining.
            if pending:
                if not active and engine.has_unfinished_requests() is False:
                    session.switch(session.llm, session.mode)
                report = _collector(session.rpc(session.llm, "compact_get", request_ids=list(pending)))
                observe(report)
                released = []
                for native_id, expected in pending.items():
                    row = _request_trace(report, native_id)
                    require(_fingerprint(row) == expected, "Completed trace changed before collection")
                    if row["cache_released"]:
                        released.append(native_id)
                if released:
                    drained = _collector(session.rpc(session.llm, "drain", request_ids=released))
                    observe(drained)
                    require(set(drained["drained_request_ids"]) == set(released), "Drain IDs differ")
                    for native_id in released:
                        row = _request_trace(drained, native_id)
                        require(_fingerprint(row) == pending.pop(native_id), "Drained trace differs from decoded output")
                        stats["records_drained"] += row["seen_inputs"]
            while not exhausted and len(active) + len(pending) < session.concurrency:
                try:
                    row = _request(next(source), replay=replay)
                except StopIteration:
                    exhausted = True
                    break
                require(row["key"] not in keys, "Duplicate request key within call")
                keys.add(row["key"])
                native_id = "bulk-" + session._nonce + "-" + str(session._serial)
                session._serial += 1
                if replay:
                    session.rpc(session.llm, "register_replay", request_id=native_id,
                                prompt_tokens=len(row["prompt_ids"]), replay_depths=row["replay_depths"])
                    params = session.params(temperature=0., top_p=1., top_k=-1, min_p=0.,
                        seed=row["seed"], max_tokens=1, n=1, detokenize=False, ignore_eos=True,
                        stop_token_ids=[], prompt_logprobs=0, logprobs=None,
                        logprob_token_ids=[row["generated_ids"][-1]])
                else:
                    params = session.params(**sampler, seed=row["seed"], max_tokens=row["max_tokens"],
                        n=1, detokenize=False, logprobs=0, stop_token_ids=list(stop_token_ids))
                actual_id = engine.add_request(native_id, {"prompt_token_ids": row["prompt_ids"]}, params)
                require(actual_id == native_id, "Pinned native request-ID randomization must be disabled")
                active[native_id] = row
            if not active:
                require(not pending, "Idle reset did not release completed trace history")
                continue
            require(engine.has_unfinished_requests() is True, "Native engine lost an active request")
            for output in engine.step():
                require(output.request_id in active, "Unexpected/duplicate native output request ID")
                if not output.finished:
                    continue
                native_id = output.request_id
                row = active.pop(native_id)
                report = _collector(session.rpc(session.llm, "compact_get", request_ids=[native_id]))
                observe(report)
                compact = _request_trace(report, native_id)
                result = _result(row, output, compact, replay)
                pending[native_id] = _fingerprint(compact)
                stats["requests_completed"] += 1
                stats["generated_tokens"] += len(result["generated_ids"])
                stats["prompt_only_positions"] += result["prompt_only_prediction_count"]
                stats["prefill_input_positions"] += len(row["prompt_ids"])
                yield result
        final = _collector(session.rpc(session.llm, "status"))
        observe(final)
        require(final["request_count"] == 0 and final["record_count"] == 0
                and engine.has_unfinished_requests() is False, "Run ended with uncleared history or requests")
        stats["verified_empty_after_collection"] = True
    except BaseException:
        try:
            session.rpc(session.llm, "poison", reason="Bulk trace collection failed or iterator abandoned; discard engine")
        finally:
            session._closed = True
            _shutdown(session.llm)
        raise
    finally:
        session._busy = False
        stats["wall_seconds"] = time.perf_counter() - started
        stats["tokens_per_second"] = stats["generated_tokens"] / max(stats["wall_seconds"], 1e-12)
        session.last_run_stats = stats


def decode_with_traces(session, requests, *, sampler=CONTRACT_SAMPLER, stop_token_ids=CONTRACT_STOP_IDS):
    """Yield complete responses; generated depth index0usesfinalpromptinput."""
    return _run(session, requests, sampler=sampler, stop_token_ids=stop_token_ids)


def replay_with_plan(session, requests):
    """Yield every target logprob and executed plan; no grading threshold here.

    The last target is obtained using pinned logprob_token_ids from the same
    last input logits. All earlier targets are native prompt_logprobs. This
    scores the whole original response within20480positions, without inventing
    an extra terminal-input depth or changing logits with an allowed-token mask.
    """
    return _run(session, requests, sampler=None, stop_token_ids=(), replay=True)


def phase2_request(original_request, phase1_result, header_ids, *, cap=16384, tokenizer=None):
    """Construct only the already-decided force call; caller owns plan_caps."""
    require(cap == 16384, "This packet uses the approved16384outputcap")
    original = _request(original_request)
    require(original["key"] == phase1_result["key"], "Phase1 result belongs to another request")
    generated = ids(phase1_result["generated_ids"], "phase1 generated IDs")
    header = ids(header_ids, "forcing header IDs")
    cut = cap - 1024
    require(len(generated) >= cut and 0 < len(header) < 1024 and 151668 in header,
            "Insufficient force prefix or invalid thinking-close header IDs")
    if tokenizer is not None:
        require(header == list(tokenizer.encode(FORCING_HEADER, add_special_tokens=False)),
                "Forcing header differs from the verified artifact tokenizer")
    result = {"key": original["key"] + ":phase2", "prompt_ids": original["prompt_ids"] + generated[:cut] + header,
              "seed": original["seed"] + 7919, "max_tokens": cap - cut - len(header),
              "phase": "phase2", "original_prompt_tokens": len(original["prompt_ids"]),
              "forced_prefix_tokens": cut, "forcing_header_tokens": len(header),
              "forcing_header_text_expected": FORCING_HEADER, "forcing_header_ids": header,
              "forcing_header_tokenizer_verified": tokenizer is not None}
    return _request(result)
