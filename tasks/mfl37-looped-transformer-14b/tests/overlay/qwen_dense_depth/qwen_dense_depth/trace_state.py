"""Request-scoped execution trace ledger; independent of torch and vLLM.

The model calls begin before work and commit only after all scheduled layer
work succeeds. Execution depths must come from executed branches, independently
of selected depths. This ledger cannot establish native scheduler idleness or
release KV mappings: the runtime adapter owns those observations and actions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import base64


MODES = ("off", "adaptive", "deep", "replay")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _mode(value):
    if value not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return value


def _request_id(value):
    if type(value) is not str or not value:
        raise ValueError("request_id must be a nonempty string")
    return value


@dataclass(frozen=True)
class ChunkTicket:
    request_id: str
    cache_epoch: int
    number: int
    positions: tuple[int, ...]


@dataclass
class _Request:
    request_id: str
    mode: str
    cache_epoch: int
    prompt_tokens: int
    expected_inputs: int | None
    replay_depths: tuple[int, ...] | None = None
    seen_inputs: int = 0
    selected_tokens: int = 0
    phase: str = "active"
    cache_released: bool = False
    retired_after_reset: bool = False
    validation_error: str | None = None
    ticket: ChunkTicket | None = None
    # Two bytes per normal committed position, rather than a dictionary with
    # duplicated request identity and position fields. Contiguity is already
    # enforced before execution. Sparse exceptional values preserve invalid
    # observations for the legacy diagnostic snapshot; they are never graded.
    selected_depths: bytearray = field(default_factory=bytearray)
    executed_depths: bytearray = field(default_factory=bytearray)
    exceptional_depths: dict[int, tuple[int, int]] = field(default_factory=dict)


class DepthTraceState:
    """One worker's ledger for explicit request IDs and cache generations.

    Rank zero can retain records; other TP ranks can set ``collect_records``
    false while enforcing the same lifecycle and execution checks. No trace is
    silently truncated: exhausting the record bound fails before new work.
    """

    def __init__(self, *, mode="adaptive", max_depth=2, collect_records=True,
                 max_records=2_000_000, max_positions=32768):
        self.mode = _mode(mode)
        self.max_depth = _integer(max_depth, "max_depth", 1)
        self.max_records = _integer(max_records, "max_records", 1)
        self.max_positions = _integer(max_positions, "max_positions", 1)
        if type(collect_records) is not bool:
            raise TypeError("collect_records must be bool")
        self.collect_records = collect_records
        self.cache_epoch = 0
        self.engine_error = None
        self.pending_mode = None
        self._requests = {}
        self._next_ticket = 0
        self._record_count = 0
        self._reserved_records = 0
        self._high_water_record_count = 0
        self._high_water_compact_storage_bytes = 0

    def _healthy(self):
        if self.engine_error is not None:
            raise RuntimeError("Depth runtime is poisoned; discard this engine: " + self.engine_error)

    def _ready(self):
        self._healthy()
        if self.pending_mode is not None:
            raise RuntimeError("Depth mode switch is prepared; new forward work is blocked")

    def _get(self, request_id):
        _request_id(request_id)
        if request_id not in self._requests:
            raise KeyError("Unregistered request: " + request_id)
        return self._requests[request_id]

    def _check_epoch_mode(self, cache_epoch, mode):
        _integer(cache_epoch, "cache_epoch")
        if cache_epoch != self.cache_epoch or _mode(mode) != self.mode:
            raise ValueError("Stale cache epoch or changed depth mode; use fresh request caches")

    def register_request(self, request_id, *, prompt_tokens, cache_epoch, mode,
                         expected_inputs=None, replay_depths=None):
        self._ready()
        _request_id(request_id)
        self._check_epoch_mode(cache_epoch, mode)
        _integer(prompt_tokens, "prompt_tokens", 1)
        if prompt_tokens > self.max_positions:
            raise ValueError("Prompt exceeds configured context positions")
        if mode == "replay":
            if replay_depths is None:
                raise ValueError("Audit replay requires a complete explicit per-input depth plan")
            replay_depths = tuple(replay_depths)
            if any(type(d) is not int or not 1 <= d <= self.max_depth for d in replay_depths):
                raise ValueError("Replay depths must be integers within the declared range")
            if expected_inputs is not None and expected_inputs != len(replay_depths):
                raise ValueError("Replay plan length differs from expected_inputs")
            expected_inputs = len(replay_depths)
        elif replay_depths is not None:
            raise ValueError("Explicit depth plans are reserved for audit replay mode")
        if expected_inputs is not None:
            _integer(expected_inputs, "expected_inputs", prompt_tokens)
            if expected_inputs > self.max_positions:
                raise ValueError("Expected input count exceeds configured context positions")
        if request_id in self._requests:
            raise ValueError("Request ID already has trace history; clear released histories before reuse")
        self._requests[request_id] = _Request(request_id, mode, cache_epoch, prompt_tokens, expected_inputs,
                                             replay_depths=replay_depths)

    def begin_chunk(self, request_id, *, cache_epoch, mode, positions):
        """Validate a scheduled real-token chunk before any cache mutation.

        Padding rows and profiling forwards must not be submitted here. Prefix
        hits or missing scheduled positions fail instead of inventing a trace
        for computation this request did not execute.
        """
        self._ready()
        self._check_epoch_mode(cache_epoch, mode)
        request = self._get(request_id)
        if request.phase != "active" or request.cache_released or request.ticket is not None:
            raise RuntimeError("Request is finished, invalid, released, or already in flight")
        if request.cache_epoch != cache_epoch or request.mode != mode:
            raise ValueError("Request cache belongs to another epoch or mode")
        positions = tuple(positions)
        if not positions or any(type(p) is not int for p in positions):
            raise ValueError("Chunk positions must be a nonempty integer sequence")
        end = request.seen_inputs + len(positions)
        if positions != tuple(range(request.seen_inputs, end)):
            raise ValueError("Each request must execute contiguous input positions beginning at zero")
        if end > self.max_positions or (request.expected_inputs is not None and end > request.expected_inputs):
            raise ValueError("Chunk exceeds expected request/context input count")
        if self.collect_records and self._record_count + self._reserved_records + len(positions) > self.max_records:
            raise RuntimeError("Depth trace capacity exhausted; collect and clear released histories")
        ticket = ChunkTicket(request_id, cache_epoch, self._next_ticket, positions)
        self._next_ticket += 1
        request.ticket = ticket
        self._reserved_records += len(positions) if self.collect_records else 0
        self._high_water_record_count = max(self._high_water_record_count,
                                           self._record_count + self._reserved_records)
        return ticket

    def _ticket_request(self, ticket):
        if not isinstance(ticket, ChunkTicket):
            raise TypeError("Expected the exact ChunkTicket returned by begin_chunk")
        request = self._get(ticket.request_id)
        if request.ticket is not ticket:
            raise ValueError("Unknown, stale, or already committed chunk ticket")
        return request

    def _end_ticket(self, request, ticket):
        request.ticket = None
        self._reserved_records -= len(ticket.positions) if self.collect_records else 0

    def fail_chunk(self, ticket, reason):
        """Invalidate a partially executed request; its KV must be released.

        Failed work has no complete per-token depth claim. Previously committed
        records remain available, marked by the request's validation error.
        """
        request = self._ticket_request(ticket)
        if type(reason) is not str or not reason:
            raise ValueError("Failure reason must be a nonempty string")
        self._end_ticket(request, ticket)
        request.validation_error = reason
        request.phase = "failed"

    def commit_chunk(self, ticket, *, selected_depths, executed_depths):
        self._healthy()
        request = self._ticket_request(ticket)
        selected, executed = list(selected_depths), list(executed_depths)
        if len(selected) != len(ticket.positions) or len(executed) != len(ticket.positions):
            self.fail_chunk(ticket, "Selected/executed depth lengths do not match scheduled real tokens")
            raise ValueError(request.validation_error)
        if any(type(d) is not int or d < 1 for d in selected + executed):
            self.fail_chunk(ticket, "Depths must be positive integers; bool is not a depth")
            raise ValueError(request.validation_error)
        error = None
        if any(d > self.max_depth for d in selected + executed):
            error = "Observed depth exceeds the declared maximum"
        elif selected != executed:
            error = "Selected depth differs from physically executed depth"
        elif request.mode == "off" and any(d != 1 for d in executed):
            error = "Forced single pass executed extra work"
        elif request.mode == "deep" and any(d != self.max_depth for d in executed):
            error = "Forced deep mode did not execute the declared depth"
        elif request.mode == "replay" and tuple(selected) != request.replay_depths[ticket.positions[0]:ticket.positions[-1] + 1]:
            error = "Executed replay decisions differ from the explicit per-input depth plan"
        # Preserve the actual observations, including dishonest/invalid values.
        if self.collect_records:
            if all(d <= 255 for d in selected + executed):
                request.selected_depths.extend(selected)
                request.executed_depths.extend(executed)
            else:
                for position, decision, actual in zip(ticket.positions, selected, executed):
                    request.selected_depths.append(min(decision, 255))
                    request.executed_depths.append(min(actual, 255))
                    if decision > 255 or actual > 255:
                        request.exceptional_depths[position] = (decision, actual)
            self._record_count += len(ticket.positions)
            self._high_water_compact_storage_bytes = max(self._high_water_compact_storage_bytes,
                                                        2 * self._record_count)
        request.seen_inputs += len(ticket.positions)
        request.selected_tokens += sum(d > 1 for d in selected)
        self._end_ticket(request, ticket)
        if error is not None:
            request.validation_error = error
            request.phase = "failed"
            raise ValueError(error)

    def finish_request(self, request_id, *, expected_inputs=None):
        """Mark computation finished; this does not release native KV mappings."""
        self._ready()
        request = self._get(request_id)
        if request.phase != "active" or request.ticket is not None:
            raise RuntimeError("Cannot finish a failed/finished request or in-flight chunk")
        if expected_inputs is not None:
            _integer(expected_inputs, "expected_inputs", request.prompt_tokens)
            if request.expected_inputs is not None and request.expected_inputs != expected_inputs:
                raise ValueError("Final expected input count differs from registration")
            request.expected_inputs = expected_inputs
        if request.seen_inputs < request.prompt_tokens or (
                request.expected_inputs is not None and request.seen_inputs != request.expected_inputs):
            request.phase = "failed"
            request.validation_error = "Finished request has incomplete executed input coverage"
            raise ValueError(request.validation_error)
        request.phase = "finished"

    def abort_request(self, request_id, reason):
        request = self._get(request_id)
        if type(reason) is not str or not reason:
            raise ValueError("Abort reason must be a nonempty string")
        if request.ticket is not None:
            self.fail_chunk(request.ticket, reason)
        elif request.cache_released:
            raise RuntimeError("Cannot abort a released request")
        else:
            request.phase = "failed"
            request.validation_error = reason

    def release_request(self, request_id):
        """Runtime-only acknowledgement after the scheduler releases real KV."""
        request = self._get(request_id)
        if request.ticket is not None or request.phase == "active":
            raise RuntimeError("Finish or abort request work before acknowledging cache release")
        if request.cache_released:
            raise ValueError("Request cache release already acknowledged")
        request.cache_released = True

    def prepare_switch(self, *, mode, expected_epoch):
        self._ready()
        _mode(mode)
        if _integer(expected_epoch, "expected_epoch") != self.cache_epoch:
            raise ValueError("Stale switch epoch")
        if any(r.ticket is not None for r in self._requests.values()):
            raise RuntimeError("Depth ledger still has in-flight work")
        # The native engine may already be idle while its last scheduler update
        # leaves retained entries in the worker. Quarantine them, rather than
        # confusing ledger retention with native unfinished requests.
        self.pending_mode = mode
        return self.status()

    def commit_switch(self, *, mode, expected_epoch):
        """Call only after native reset and backend metadata-reset hooks pass."""
        self._healthy()
        _mode(mode)
        _integer(expected_epoch, "expected_epoch")
        if self.pending_mode != mode or expected_epoch != self.cache_epoch:
            raise ValueError("Switch was not prepared for this mode/epoch")
        for request in self._requests.values():
            if not request.cache_released:
                request.cache_released = True
                request.retired_after_reset = True
                if request.phase == "active":
                    # Native reset proves mappings are gone, not whether a
                    # sampler completed or aborted this request.
                    request.phase = "retired"
        self.mode = mode
        self.cache_epoch += 1
        self.pending_mode = None
        return self.status()

    def cancel_switch(self, *, expected_epoch):
        self._healthy()
        _integer(expected_epoch, "expected_epoch")
        if expected_epoch != self.cache_epoch:
            raise ValueError("Cannot cancel an already committed or stale switch")
        self.pending_mode = None
        return self.status()

    def poison(self, reason):
        if type(reason) is not str or not reason:
            raise ValueError("Poison reason must be a nonempty string")
        self.engine_error = reason
        return self.status()

    def clear_released(self):
        self._ready()
        if any(not r.cache_released or r.ticket is not None for r in self._requests.values()):
            raise RuntimeError("Clear requires every request cache to be released")
        self._requests.clear()
        self._record_count = 0
        return self.status()

    def status(self):
        return {
            "schema": "looped-qwen/depth-trace-status/v1", "mode": self.mode,
            "cache_epoch": self.cache_epoch, "pending_mode": self.pending_mode,
            "engine_error": self.engine_error, "collect_records": self.collect_records,
            "record_count": self._record_count,
            "reserved_record_count": self._reserved_records,
            "max_records": self.max_records,
            "request_count": len(self._requests),
            # Logical depth-array payload only; not allocator/RPC overhead or RSS.
            "compact_storage_bytes": 2 * self._record_count,
            "high_water_record_count": self._high_water_record_count,
            "high_water_compact_storage_bytes": self._high_water_compact_storage_bytes,
            "exceptional_depth_positions": sum(len(r.exceptional_depths) for r in self._requests.values()),
            "ledger_retained_caches": sum(not r.cache_released for r in self._requests.values()),
            "ledger_inflight_chunks": sum(r.ticket is not None for r in self._requests.values()),
            "native_scheduler_idle_verified": False,
        }

    def request_status(self, request_id):
        """O(1) committed lengths for the runtime's compact second-pass KV."""
        request = self._get(request_id)
        return {"request_id": request_id, "mode": request.mode,
                "cache_epoch": request.cache_epoch,
                "prompt_tokens": request.prompt_tokens,
                "expected_inputs": request.expected_inputs,
                "has_replay_plan": request.replay_depths is not None,
                "committed_position_count": request.seen_inputs,
                "selected_token_count": request.selected_tokens,
                "phase": request.phase, "cache_released": request.cache_released,
                "inflight": request.ticket is not None,
                "validation_error": request.validation_error}

    def replay_depths_for_chunk(self, request_id, *, start_position, count):
        """Return only this audit chunk's explicit plan; never infer decisions."""
        request = self._get(request_id)
        _integer(start_position, "start_position")
        _integer(count, "count", 1)
        if request.mode != "replay" or request.replay_depths is None:
            raise ValueError("Request has no explicit audit replay plan")
        if request.phase != "active" or request.cache_released:
            raise RuntimeError("Replay request is no longer active")
        if start_position != request.seen_inputs or start_position + count > len(request.replay_depths):
            raise ValueError("Replay slice must match the next contiguous scheduled chunk")
        return request.replay_depths[start_position:start_position + count]

    def snapshot(self, *, request_ids=None, start_position=0):
        _integer(start_position, "start_position")
        if request_ids is not None and type(request_ids) not in (list, tuple):
            raise TypeError("request_ids must be a list or tuple of request strings")
        ids = list(self._requests) if request_ids is None else list(request_ids)
        for request_id in ids:
            _request_id(request_id)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate requested trace IDs")
        requests = {}
        for request_id in ids:
            r = self._get(request_id)
            requests[request_id] = {
                "mode": r.mode, "cache_epoch": r.cache_epoch, "prompt_tokens": r.prompt_tokens,
                "expected_inputs": r.expected_inputs, "seen_inputs": r.seen_inputs,
                "selected_tokens": r.selected_tokens, "phase": r.phase,
                "cache_released": r.cache_released, "validation_error": r.validation_error,
                "retired_after_reset": r.retired_after_reset,
                "complete": r.phase == "finished" and r.validation_error is None,
                "records": self._legacy_records(r, start_position),
            }
        return {**self.status(), "schema": "looped-qwen/depth-trace/v1",
                "observation": "completed_model_forward_execution",
                "position_convention": "input_position predicts prediction_position=input_position+1; generated_position is relative to prompt length, not a claim that the sampler emitted a token",
                "requests": requests}


    @staticmethod
    def _legacy_records(request, start_position):
        """Materialize the old diagnostic shape only for an explicit get."""
        records = []
        for position in range(start_position, len(request.selected_depths)):
            decision, actual = request.exceptional_depths.get(position, (
                request.selected_depths[position], request.executed_depths[position]))
            prediction = position + 1
            records.append({
                "request_id": request.request_id, "cache_epoch": request.cache_epoch,
                "input_position": position, "prediction_position": prediction,
                "generated_position": prediction - request.prompt_tokens
                                      if prediction >= request.prompt_tokens else None,
                "selected_depth": decision, "executed_depth": actual, "depth": actual,
            })
        return records

    def compact_snapshot(self, *, request_ids, start_position=0):
        """Return compact completed observations, never an answer-success claim.

        Base64 keeps the existing safe RPC's scalar/container codec unchanged.
        Depth arrays use implicit contiguous input positions in [input_start,
        input_stop). Counts cover the whole request even when a caller requests
        only generated-prediction positions. An active request can be inspected
        between forward calls; only native cache release permits draining it.
        """
        self._healthy()
        _integer(start_position, "start_position")
        if type(request_ids) not in (list, tuple) or not request_ids:
            raise ValueError("compact_snapshot requires explicit nonempty request_ids")
        ids = list(request_ids)
        for request_id in ids:
            _request_id(request_id)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate requested trace IDs")
        requests = {}
        for request_id in ids:
            r = self._get(request_id)
            if r.validation_error is not None or r.phase == "failed" or r.ticket is not None:
                raise RuntimeError("Compact trace requires valid committed observations; use get for failure diagnostics")
            if self.collect_records and (len(r.selected_depths) != r.seen_inputs
                                         or len(r.executed_depths) != r.seen_inputs
                                         or r.exceptional_depths):
                raise RuntimeError("Compact trace has incomplete or invalid stored depth coverage")
            begin = min(start_position, r.seen_inputs)
            requests[request_id] = {
                "mode": r.mode, "cache_epoch": r.cache_epoch,
                "prompt_tokens": r.prompt_tokens, "expected_inputs": r.expected_inputs,
                "seen_inputs": r.seen_inputs, "selected_tokens": r.selected_tokens,
                "phase": r.phase, "cache_released": r.cache_released,
                "retired_after_reset": r.retired_after_reset,
                "validation_error": r.validation_error,
                "complete": r.phase == "finished" and r.validation_error is None,
                "prompt_input_count": min(r.seen_inputs, r.prompt_tokens),
                "prompt_only_prediction_count": min(r.seen_inputs, r.prompt_tokens - 1),
                "generation_start_input_position": r.prompt_tokens - 1,
                "input_start": begin, "input_stop": r.seen_inputs,
                "stored_input_count": len(r.selected_depths),
                "depth_encoding": "uint8-base64",
                "selected_depths_b64": base64.b64encode(r.selected_depths[begin:]).decode("ascii"),
                "executed_depths_b64": base64.b64encode(r.executed_depths[begin:]).decode("ascii"),
            }
        return {**self.status(), "schema": "looped-qwen/compact-depth-trace/v1",
                "observation": "completed_model_forward_execution",
                "position_convention": "input_position predicts token at input_position+1",
                "requests": requests}

    def drain_released(self, *, request_ids, start_position=0):
        """Collect then clear only explicit valid requests whose native KV is gone.

        Validation and report construction finish before any mutation. Unrelated
        active requests keep both their records and compact-KV selected counts.
        A request retired by the existing idle/native-reset protocol may drain,
        but its phase and complete=false remain honest in the report.
        """
        self._ready()
        report = self.compact_snapshot(request_ids=request_ids, start_position=start_position)
        for request_id in request_ids:
            request = self._get(request_id)
            if (not request.cache_released or request.ticket is not None
                    or request.phase not in ("finished", "retired")
                    or (request.phase == "retired" and not request.retired_after_reset)):
                raise RuntimeError("Drain requires this request's verified native cache release")
        for request_id in request_ids:
            request = self._requests.pop(request_id)
            self._record_count -= len(request.selected_depths)
        report.update(self.status())
        report["schema"] = "looped-qwen/compact-depth-trace/v1"
        report["drained_request_ids"] = list(request_ids)
        return report
