"""Scheduler of the service.

1. First come, first served, except that a waiting request whose remaining prompt work is small (at most
   `short_prefill_tokens` tokens after its prefix-cache hit, e.g. a follow-up question about an already cached
   document, or an agent's next turn) is admitted ahead of long waiting prompts, with up to that many tokens of the
   step's budget held back for it from running prefill chunks. Long prompts keep their arrival order among themselves
   and lose at most `short_prefill_tokens` of each step's budget, so they cannot starve. Only token counts, cache hits
   and arrival order are used; nothing about a request's content.

   The budget hold-back needs one line in Scheduler.schedule (dsv41_patches.py rewrites it to honour
   `reserved_admission_tokens`; every native admission and KV-cache check still applies).

2. After a step that carries prompt work, at most `prefill_drafts` draft tokens per request are proposed for the next
   step (instead of up to 5), so the step a newly admitted prompt waits behind is shorter.

3. Step token budget (DSV41_BUDGET_SMALL, 0 = off): the small budget while no prompt that is waiting or being
   prefilled has more than `long_prompt` (4,096) tokens of work left after its prefix-cache hit, all of them together
   have at most three times the small budget left, and at most `small_max_reqs` requests are running or waiting; the large
   one (max_num_batched_tokens) otherwise. When a few dozen short prompts arrive at once, the first half of them get
   their first token after one short step instead of one long one; long prompts and big bursts get the large steps
   (prefill is about 10 % faster with 16,384-token steps than with 8,192).

DSV41_CTL (development only, unset in the service): a JSON file re-read every second that can override these knobs
at run time."""
import json
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import RequestStatus


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return int(default)


class DSV41Scheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.short_prefill_tokens = _env_int("DSV41_SHORT_PREFILL", "2048")
        self.prefill_drafts = _env_int("DSV41_PREFILL_DRAFTS", "3")
        self.budget_large = self.max_num_scheduled_tokens
        self.budget_small = _env_int("DSV41_BUDGET_SMALL", "0")
        self.small_max_reqs = _env_int("DSV41_SMALL_MAX_REQS", "1024")
        self.long_prompt = _env_int("DSV41_LONG_PROMPT", "4096")
        self.reserved_admission_tokens = 0
        self._cost = {}
        self._ctl_path = os.environ.get("DSV41_CTL") or None
        self._ctl_next = 0.0
        self._ctl_mtime = None
        self._sd_default = self.dynamic_sd_lookup

    # ---------------------------------------------------------------- development switch
    def _read_ctl(self):
        now = time.monotonic()
        if now < self._ctl_next:
            return
        self._ctl_next = now + 1.0
        try:
            st = os.stat(self._ctl_path)
        except OSError:
            return
        if st.st_mtime == self._ctl_mtime:
            return
        self._ctl_mtime = st.st_mtime
        try:
            with open(self._ctl_path) as f:
                ctl = json.load(f)
        except Exception:
            return
        for k in ("short_prefill_tokens", "prefill_drafts", "budget_small", "small_max_reqs", "long_prompt"):
            if k in ctl:
                setattr(self, k, int(ctl[k]))
        if "budget_large" in ctl:
            self.budget_large = min(int(ctl["budget_large"]), self.scheduler_config.max_num_batched_tokens)
        if "sd_table" in ctl:
            if ctl["sd_table"] is None:
                self.dynamic_sd_lookup = self._sd_default
            else:
                from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
                self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                    [tuple(x) for x in ctl["sd_table"]],
                    vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                    vllm_num_speculative_tokens=self.num_spec_tokens)

    # ---------------------------------------------------------------- helpers
    def _remaining(self, request):
        key = (request.request_id, request.num_computed_tokens, request.num_tokens)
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

    def _step_budget(self):
        if self.budget_small <= 0 or self.budget_small >= self.budget_large:
            return self.budget_large
        if len(self.running) + len(self.waiting) > self.small_max_reqs:
            return self.budget_large
        L = self.long_prompt
        # The small budget only pays while the prompt work in the queue is a few small steps' worth (64 short prompts
        # arriving together: median first token 0.27 s with 8,192-token steps, 0.40 s with 16,384); for bigger bursts
        # larger steps hand out first tokens sooner (256 together: 1.01 s with 16,384, 1.19 s with 8,192).
        W_max = 3 * self.budget_small
        work = 0
        for r in self.running:
            if r.num_computed_tokens < r.num_prompt_tokens:
                left = r.num_prompt_tokens - r.num_computed_tokens
                work += left
                if left > L or work > W_max:
                    return self.budget_large
        for r in self.waiting:
            left = self._remaining(r)
            work += left
            if left > L or work > W_max:
                return self.budget_large
        return self.budget_small

    # ---------------------------------------------------------------- scheduling
    def schedule(self, throttle_prefills=False):
        if self._ctl_path:
            self._read_ctl()
        self.max_num_scheduled_tokens = self._step_budget()
        self.reserved_admission_tokens = 0
        if isinstance(self.waiting, FCFSRequestQueue) and len(self.waiting) > 1 or (
                isinstance(self.waiting, FCFSRequestQueue) and len(self.waiting) == 1
                and any(r.is_prefill_chunk for r in self.running)):
            S = self.short_prefill_tokens
            reqs = list(self.waiting)
            small = [r for r in reqs if r.status == RequestStatus.WAITING and self._remaining(r) <= S]
            if small:
                small_ids = {id(r) for r in small}
                ordered = small + [r for r in reqs if id(r) not in small_ids]  # both parts keep arrival order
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
                        need += max(1, self._remaining(r))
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
