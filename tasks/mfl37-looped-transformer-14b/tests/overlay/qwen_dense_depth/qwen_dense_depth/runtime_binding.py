"""Bind explicit request IDs to the pinned vLLM GPUModelRunner lifecycle.

No prompts, sampled tokens, or grader items are retained. Native preemption
with cache recomputation fails closed in this first version; silently reusing
the old compact selected length would be incorrect. A new engine can replay
the full input history explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MethodType


@dataclass(frozen=True)
class BatchTickets:
    request_ids: tuple[str, ...]
    query_start_loc: tuple[int, ...]
    positions: tuple[int, ...]
    previous_selected_counts: tuple[int, ...]
    tickets: tuple
    replay_depths: tuple[int, ...] | None


class RuntimeBinding:
    def __init__(self, runner, state):
        self.runner, self.state = runner, state
        if getattr(runner, "_qwen_dense_depth_binding", None) is not None:
            raise RuntimeError("GPUModelRunner already has a depth lifecycle binding")
        original = getattr(runner, "_update_states", None)
        if not callable(original) or not hasattr(runner, "input_batch"):
            raise RuntimeError("Unsupported GPUModelRunner request lifecycle API")
        self._original_update = original
        self._dummy_run_depth = 0
        self._original_dummy_run = getattr(runner, "_dummy_run", None)
        if self._original_dummy_run is not None and not callable(self._original_dummy_run):
            raise RuntimeError("Unsupported GPUModelRunner dummy-run lifecycle API")

        def update_states(native_runner, scheduler_output):
            resumed = scheduler_output.scheduled_cached_reqs.resumed_req_ids
            if resumed:
                self.state.poison("Native request-cache preemption/recompute is unsupported; discard engine")
                raise RuntimeError(self.state.engine_error)
            finished = tuple(scheduler_output.finished_req_ids)
            try:
                # Native code frees its request entries and old mappings first.
                # If it fails part way through, no ledger state is reusable.
                result = self._original_update(scheduler_output)
                for request_id in finished:
                    try:
                        status = self.state.request_status(request_id)
                    except KeyError:
                        continue  # Cancelled before its first model forward.
                    if status["cache_released"]:
                        continue
                    if status["inflight"]:
                        raise RuntimeError("Native request finished while depth work was in flight")
                    if status["phase"] == "active":
                        completed = status["committed_position_count"]
                        expected = status["expected_inputs"]
                        if completed < status["prompt_tokens"] or (expected is not None and completed != expected):
                            # finished_req_ids also includes cancellation. Keep
                            # partial-prefill/bounded-replay traces incomplete
                            # without treating ordinary cancellation as corrupt
                            # native cache state.
                            self.state.abort_request(request_id, "Native scheduler retired request before expected input coverage")
                        else:
                            # This certifies completed forward coverage only;
                            # the scheduler event does not prove a valid answer.
                            self.state.finish_request(request_id)
                    self.state.release_request(request_id)
            except Exception:
                self.state.poison("Native state update or request-finish bookkeeping failed; discard engine")
                raise
            return result

        runner._update_states = MethodType(update_states, runner)
        if self._original_dummy_run is not None:
            def dummy_run(native_runner, *args, **kwargs):
                # Pinned _dummy_run can build real-shaped attention metadata
                # without scheduler request IDs, e.g. force_attention=True.
                # Only its explicit call scope is profiling; an empty native
                # request batch is never evidence that a forward is synthetic.
                self._dummy_run_depth += 1
                try:
                    return self._original_dummy_run(*args, **kwargs)
                finally:
                    self._dummy_run_depth -= 1

            runner._dummy_run = MethodType(dummy_run, runner)
        runner._qwen_dense_depth_binding = self

    @property
    def is_profiling(self):
        return self._dummy_run_depth > 0

    def begin(self, metadata, positions):
        if self.is_profiling:
            raise RuntimeError("A native dummy run cannot open real request trace tickets")
        if positions.ndim != 1:
            raise ValueError("Dense text serving requires one-dimensional original positions")
        qstart = tuple(int(x) for x in metadata.query_start_loc.detach().cpu().tolist())
        pos = tuple(int(x) for x in positions.detach().cpu().tolist())
        batch = self.runner.input_batch
        ids = tuple(batch.req_ids)
        if (not ids or len(qstart) != len(ids) + 1 or qstart[0] != 0
                or qstart[-1] != len(pos) or len(pos) != metadata.num_actual_tokens
                or any(a >= b for a, b in zip(qstart, qstart[1:]))):
            raise ValueError("Native eager request layout differs from actual scheduled tokens")
        if len(set(ids)) != len(ids) or any(type(r) is not str or not r for r in ids):
            raise ValueError("Native batch request IDs must be unique strings")
        tickets, prior, replay = [], [], []
        try:
            for row, request_id in enumerate(ids):
                try:
                    status = self.state.request_status(request_id)
                except KeyError:
                    if self.state.mode == "replay":
                        raise RuntimeError("Register each replay request and its full depth plan before submitting it") from None
                    self.state.register_request(
                        request_id, prompt_tokens=int(batch.num_prompt_tokens[row]),
                        cache_epoch=self.state.cache_epoch, mode=self.state.mode)
                    status = self.state.request_status(request_id)
                if status["cache_released"]:
                    raise RuntimeError("Native request ID reused after cache release; preserved trace history requires a new ID or explicit cache/history reset")
                if status["prompt_tokens"] != int(batch.num_prompt_tokens[row]):
                    raise ValueError("Native prompt length differs from the registered trace/replay prompt_tokens")
                start, end = qstart[row:row + 2]
                if self.state.mode == "replay":
                    replay.extend(self.state.replay_depths_for_chunk(
                        request_id, start_position=pos[start], count=end-start))
                prior.append(status["selected_token_count"])
                tickets.append(self.state.begin_chunk(
                    request_id, cache_epoch=self.state.cache_epoch,
                    mode=self.state.mode, positions=pos[start:end]))
        except Exception:
            for ticket in tickets:
                self.state.fail_chunk(ticket, "Scheduled batch validation failed before model execution")
            raise
        return BatchTickets(ids, qstart, pos, tuple(prior), tuple(tickets),
                            tuple(replay) if self.state.mode == "replay" else None)

    def commit(self, batch, *, selected_depths, executed_depths):
        if len(selected_depths) != len(batch.positions) or len(executed_depths) != len(batch.positions):
            raise ValueError("Complete selected/executed depth arrays are required")
        for row, ticket in enumerate(batch.tickets):
            start, end = batch.query_start_loc[row:row + 2]
            self.state.commit_chunk(ticket, selected_depths=selected_depths[start:end],
                                    executed_depths=executed_depths[start:end])

    def fail(self, batch, reason):
        for ticket in batch.tickets:
            if self.state.request_status(ticket.request_id)["inflight"]:
                self.state.fail_chunk(ticket, reason)
        self.state.poison(reason + "; native KV may be partially written, discard engine")

    def reset(self, *, expected_epoch):
        if self.state.cache_epoch != expected_epoch or self.state.pending_mode is None:
            raise RuntimeError("Backend reset requires a matching prepared transition")
        # Selected-prefix lengths live only in the ledger. No unmanaged KV or
        # metadata survives a forward; native reset released its page mappings.
        return {"selected_cache_backend": "native_paged_attention",
                "persistent_metadata_objects": 0, "expected_epoch": expected_epoch}

