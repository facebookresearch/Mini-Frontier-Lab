"""Scheduler of the service.

1. First come, first served, except that a waiting request whose remaining prompt work is
small (at most `short_prefill_tokens` tokens after its prefix-cache hit, e.g. a follow-up question about an already
cached document, or an agent's next turn) is admitted ahead of long waiting prompts, with up to that many tokens of
the step's budget held back for it from running prefill chunks. Requests that have waited 4 seconds take precedence in arrival order. Only token counts,
cache hits and arrival order are used; nothing about a request's content.

The budget hold-back needs one line in Scheduler.schedule (dsv41_patches.py rewrites it to honour
`reserved_admission_tokens`; every native admission and KV-cache check still applies).

2. After a step that carries prompt work, at most `prefill_drafts` (3) draft tokens per request are proposed for the
   next step (instead of up to 5), so the step a newly admitted prompt waits behind is shorter; 3 is also a draft
   count the CUDA graphs cover. The target uses standard speculative verification."""
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import RequestStatus


class _Admission(AsyncScheduler):
    short_prefill_tokens = 2048
    # At most this many drafts are proposed after a step that carries prompt work (-1: no limit), so the step a newly
    # admitted prompt waits behind is shorter.
    prefill_drafts = int(os.environ.get("DSV41_PREFILL_DRAFTS", "3"))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reserved_admission_tokens = 0
        self._cost = {}

    def _remaining(self, request, epoch):
        key = (request.request_id, request.num_computed_tokens, request.num_tokens, epoch)
        hit = self._cost.get(request.request_id)
        if hit is not None and hit[0] == key:
            return hit[1]
        computed = request.num_computed_tokens
        if not computed:
            mgr = self.kv_cache_manager
            try:
                if mgr.prefix_cache_lookup_enabled(request):
                    _, computed, _ = mgr.coordinator.find_longest_cache_hit(
                        request.block_hashes, request.num_tokens - 1)
            except Exception:
                computed = 0
        remaining = max(0, request.num_tokens - computed)
        self._cost[request.request_id] = (key, remaining)
        return remaining

    def schedule(self, throttle_prefills=False):
        self.reserved_admission_tokens = 0
        if (not throttle_prefills and isinstance(self.waiting, FCFSRequestQueue)
                and self.waiting and len(self.running) < self.max_num_active_reqs
                and (len(self.waiting) > 1 or any(r.is_prefill_chunk for r in self.running))):
            S = self.short_prefill_tokens
            reqs = list(self.waiting)
            now = time.time()
            epoch = int(now * 2)  # A waiting prefix can become cached or be evicted.
            aged = sorted((r for r in reqs if now - r.arrival_time >= 4.0),
                          key=lambda r: r.arrival_time)
            aged_ids = {id(r) for r in aged}
            small = [r for r in reqs if id(r) not in aged_ids
                     and r.status == RequestStatus.WAITING and self._remaining(r, epoch) <= S]
            if small or aged:
                first = aged_ids.union(id(r) for r in small)
                ordered = aged + small + [r for r in reqs if id(r) not in first]
                if ordered != reqs:
                    self.waiting.clear()
                    self.waiting.extend(ordered)
                # Hold budget back only while a long prompt is being prefilled: otherwise the running loop
                # leaves room for the waiting queue anyway, and small ones now come first in it.
                long_running = any(
                    r.is_prefill_chunk and r.num_tokens - r.num_computed_tokens > S for r in self.running)
                if long_running and len(self.running) < self.max_num_active_reqs:
                    need = 0
                    for r in small:
                        need += max(1, self._remaining(r, epoch))
                        if need >= S:
                            break
                    self.reserved_admission_tokens = min(S, need, self.max_num_scheduled_tokens // 4)
        if len(self._cost) > 4 * len(self.requests) + 1024:
            self._cost = {k: v for k, v in self._cost.items() if k in self.requests}
        return super().schedule(throttle_prefills=throttle_prefills)

    def _update_after_schedule(self, output):
        k = self.prefill_drafts
        if k >= 0 and output.num_spec_tokens_to_schedule > k:
            for rid in output.num_scheduled_tokens:
                r = self.requests.get(rid)
                if r is not None and r.num_computed_tokens < r.num_prompt_tokens:
                    output.num_spec_tokens_to_schedule = k
                    break
        super()._update_after_schedule(output)


from hopper_cadence import Cadence

class DSV41Scheduler(Cadence,_Admission):
    focus_seconds=1.0
    retry_steps=24
