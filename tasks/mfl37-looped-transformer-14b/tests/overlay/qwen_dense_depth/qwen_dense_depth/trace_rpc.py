"""Data-only named worker RPCs for the dense depth-aware vLLM adapter.

Set worker_extension_cls=WORKER_EXTENSION_CLS. The native worker supplies
get_model(), rank, and model_runner. No callable is passed through collective_rpc.
Sampling remains entirely in the grader/native engine.
"""
from __future__ import annotations

import math

from .trace_state import DepthTraceState, MODES


WORKER_EXTENSION_CLS = "qwen_dense_depth.trace_rpc.QwenDenseDepthWorkerExtension"
OPERATIONS = ("install", "status", "capacity", "get", "compact_get", "drain", "clear", "register_replay",
              "prepare_switch", "commit_switch", "cancel_switch", "poison")


def _data_only(value):
    """Reject callable/tensor/custom objects before the engine codec sees them."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) in (list, tuple):
        for item in value:
            _data_only(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _data_only(item)
        return
    raise TypeError("Depth RPC accepts only finite builtin scalar/container data")


def _model_state(worker):
    model = worker.get_model()
    state = getattr(model, "depth_trace_state", None)
    if not isinstance(state, DepthTraceState):
        raise RuntimeError("Registered model does not expose DepthTraceState")
    return model, state


def _report(worker, payload):
    if type(worker.rank) is not int or worker.rank < 0:
        raise ValueError("Native worker must expose its nonnegative integer rank")
    result = {**payload, "worker_rank": worker.rank}
    _data_only(result)
    return result


class QwenDenseDepthWorkerExtension:
    """Namespaced methods only; no constructor or native-worker overrides."""

    def qwen_dense_depth_install(self):
        model, state = _model_state(self)
        hook = getattr(model, "install_depth_runtime", None)
        if not callable(hook):
            raise RuntimeError("Model lacks the required model-runner lifecycle installation hook")
        result = hook(self.model_runner)
        return _report(self, {**state.status(), "runtime_installation": result})

    def qwen_dense_depth_status(self):
        _, state = _model_state(self)
        return _report(self, state.status())

    def qwen_dense_depth_capacity(self, *, verify=False, sequence_ceiling=64):
        _data_only({"verify": verify, "sequence_ceiling": sequence_ceiling})
        from .bulk_capacity import capacity_report
        return _report(self, capacity_report(self, verify=verify, sequence_ceiling=sequence_ceiling))

    def qwen_dense_depth_get(self, *, request_ids=None, start_position=0):
        _data_only({"request_ids": request_ids, "start_position": start_position})
        _, state = _model_state(self)
        return _report(self, state.snapshot(request_ids=request_ids, start_position=start_position))

    def qwen_dense_depth_compact_get(self, *, request_ids, start_position=0):
        _data_only({"request_ids": request_ids, "start_position": start_position})
        _, state = _model_state(self)
        return _report(self, state.compact_snapshot(request_ids=request_ids, start_position=start_position))

    def qwen_dense_depth_drain(self, *, request_ids, start_position=0):
        _data_only({"request_ids": request_ids, "start_position": start_position})
        _, state = _model_state(self)
        return _report(self, state.drain_released(request_ids=request_ids, start_position=start_position))

    def qwen_dense_depth_clear(self):
        _, state = _model_state(self)
        return _report(self, state.clear_released())

    def qwen_dense_depth_register_replay(self, *, request_id, prompt_tokens, replay_depths):
        """Register audit-only depths; this RPC never submits a sampling request."""
        _data_only(replay_depths)
        _, state = _model_state(self)
        if state.mode != "replay":
            raise ValueError("Explicit depth plans require audit replay mode")
        state.register_request(request_id, prompt_tokens=prompt_tokens,
                               replay_depths=replay_depths, mode="replay", cache_epoch=state.cache_epoch)
        return _report(self, {**state.status(), "request": state.request_status(request_id)})

    def qwen_dense_depth_prepare_switch(self, *, mode, expected_epoch):
        _, state = _model_state(self)
        return _report(self, state.prepare_switch(mode=mode, expected_epoch=expected_epoch))

    def qwen_dense_depth_commit_switch(self, *, mode, expected_epoch):
        """Internal protocol step: use switch_depth_mode, not this RPC alone.

        The driver must have checked native idleness and successfully reset
        prefix mappings after prepare. No caller-supplied Boolean certifies
        that work. The model hook clears selected-cache bookkeeping after the
        native mapping reset; it must not itself advance the ledger epoch.
        """
        model, state = _model_state(self)
        if (type(expected_epoch) is not int or state.cache_epoch != expected_epoch
                or state.pending_mode != mode or state.engine_error is not None):
            raise ValueError("Commit requires a healthy matching prepared mode/epoch")
        hook = getattr(model, "reset_depth_cache_state", None)
        if not callable(hook):
            raise RuntimeError("Model lacks the required selected-cache metadata reset hook")
        reset_result = hook(expected_epoch=expected_epoch)
        _data_only(reset_result)
        return _report(self, {**state.commit_switch(mode=mode, expected_epoch=expected_epoch),
                              "metadata_reset_result": reset_result})

    def qwen_dense_depth_cancel_switch(self, *, expected_epoch):
        _, state = _model_state(self)
        return _report(self, state.cancel_switch(expected_epoch=expected_epoch))

    def qwen_dense_depth_poison(self, *, reason):
        _, state = _model_state(self)
        return _report(self, state.poison(reason))


def call_depth_rpc(llm, operation, *, rpc_timeout=30, **kwargs):
    if type(operation) is not str or operation not in OPERATIONS:
        raise ValueError("Unknown named depth RPC operation")
    if (type(rpc_timeout) not in (int, float) or not math.isfinite(rpc_timeout)
            or rpc_timeout <= 0):
        raise ValueError("RPC timeout must be finite and positive")
    _data_only(kwargs)
    return llm.collective_rpc("qwen_dense_depth_" + operation,
                              timeout=rpc_timeout, args=(), kwargs=kwargs)


def _consensus(reports, *, mode=None, epoch=None, pending=None):
    if not isinstance(reports, (list, tuple)) or not reports:
        raise RuntimeError("No worker reports returned")
    _data_only(reports)
    if any(type(report) is not dict for report in reports):
        raise RuntimeError("Worker report is not a scalar-data mapping")
    ranks = [r.get("worker_rank") for r in reports]
    if any(type(rank) is not int or rank < 0 for rank in ranks) or len(set(ranks)) != len(ranks):
        raise RuntimeError("Duplicate or invalid worker rank reports")
    if sum(r.get("collect_records") is True for r in reports) != 1:
        raise RuntimeError("Exactly one worker must own stored trace records")
    epochs = {r.get("cache_epoch") for r in reports}
    modes = {r.get("mode") for r in reports}
    if (len(epochs) != 1 or len(modes) != 1 or any(r.get("engine_error") is not None for r in reports)
            or any(r.get("pending_mode") != pending for r in reports)):
        raise RuntimeError("Worker depth modes, epochs, or lifecycle states disagree")
    actual_epoch, actual_mode = next(iter(epochs)), next(iter(modes))
    if type(actual_epoch) is not int or actual_mode not in MODES:
        raise RuntimeError("Invalid worker mode/epoch")
    if (mode is not None and actual_mode != mode) or (epoch is not None and actual_epoch != epoch):
        raise RuntimeError("Workers did not complete the requested depth transition")
    return actual_epoch, actual_mode


def _native_idle(llm):
    engine = getattr(llm, "llm_engine", None)
    check = getattr(engine, "has_unfinished_requests", None)
    if not callable(check):
        raise RuntimeError("Cannot verify native engine idleness; no depth mode switch is allowed")
    if check() is not False:
        raise RuntimeError("Native engine has unfinished requests; depth mode switch refused")


def _poison_after_failed_transition(llm, rpc_timeout):
    try:
        call_depth_rpc(llm, "poison", rpc_timeout=rpc_timeout,
                       reason="Partial or uncertain depth mode transition; discard the engine")
    except Exception:
        # The raised driver error still requires discarding unreachable workers.
        pass


def switch_depth_mode(llm, mode, *, rpc_timeout=30):
    """Cache-safe driver protocol on an exclusively owned, idle native LLM.

    Do not submit requests concurrently with this helper. Successful native
    reset invalidates paged KV mappings, so zeroing their storage is unnecessary.
    Retained worker entries are quarantined during prepare and retired only
    after the native reset. Uncertain/partial commits require a fresh engine.
    """
    if type(mode) is not str or mode not in MODES:
        raise ValueError("Unknown depth mode")
    _native_idle(llm)
    reports = call_depth_rpc(llm, "status", rpc_timeout=rpc_timeout)
    epoch, old_mode = _consensus(reports)
    commit_attempted = False
    try:
        prepared = call_depth_rpc(llm, "prepare_switch", rpc_timeout=rpc_timeout,
                                  mode=mode, expected_epoch=epoch)
        _consensus(prepared, mode=old_mode, epoch=epoch, pending=mode)
        reset = getattr(llm, "reset_prefix_cache", None)
        if not callable(reset) or reset(reset_running_requests=False) is not True:
            raise RuntimeError("Native prefix cache reset did not succeed")
        _native_idle(llm)
        commit_attempted = True
        committed = call_depth_rpc(llm, "commit_switch", rpc_timeout=rpc_timeout,
                                   mode=mode, expected_epoch=epoch)
        _consensus(committed, mode=mode, epoch=epoch + 1)
        if any(r.get("ledger_retained_caches") != 0 for r in committed):
            raise RuntimeError("Depth transition retained request-cache bookkeeping")
        return {"schema": "looped-qwen/depth-mode-switch/v1", "mode": mode,
                "cache_epoch": epoch + 1, "native_idle_checks": 2,
                "native_prefix_reset_succeeded": True, "workers": committed}
    except Exception:
        if commit_attempted:
            _poison_after_failed_transition(llm, rpc_timeout)
            raise RuntimeError("Depth switch commit failed or disagreed; discard the engine") from None
        try:
            cancelled = call_depth_rpc(llm, "cancel_switch", rpc_timeout=rpc_timeout, expected_epoch=epoch)
            _consensus(cancelled, mode=old_mode, epoch=epoch)
        except Exception:
            _poison_after_failed_transition(llm, rpc_timeout)
            raise RuntimeError("Depth switch rollback failed; discard the engine") from None
        raise
