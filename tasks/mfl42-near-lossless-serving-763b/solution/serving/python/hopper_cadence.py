"""Bounded short decode turns and retries for repeatedly unproductive speculation.

Only scheduling changes: no proposed or emitted token value is inspected.
Actual target sampling, retained prompt state and verification stay in vLLM.
"""
import time
from itertools import islice
class Cadence:
    focus_seconds=0.
    retry_steps=0
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self._stream_since=None
        self._recent_drafts={}
    def _short_turn(self):
        if self.focus_seconds<=0 or not self.running:return False
        # Let normal continuous batching handle busy decode cohorts. When a
        # few newly streaming requests sit beside a large backlog, give them
        # bounded consecutive decode steps. One full-sized prefill grant per
        # quantum preserves progress under a continuous arrival stream.
        dec=0;fresh=False;pressure=False
        for r in self.running:
            if r.is_prefill_chunk:
                pressure |= r.num_prompt_tokens-r.num_computed_tokens>=98304
            else:
                dec+=1
                fresh |= 0<r.num_output_tokens<128
        if not fresh or dec>32:return False
        epoch=int(time.time()*2)
        for r in islice(self.waiting,8):
            if r.num_tokens-r.num_computed_tokens<=self.short_prefill_tokens:return False
            cost=self._remaining(r,epoch)
            if cost<=self.short_prefill_tokens:return False
            pressure |= cost>=98304
        return pressure
    def schedule(self,throttle_prefills=False):
        if self._short_turn():
            now=time.monotonic()
            if self._stream_since is None:self._stream_since=now
            if now-self._stream_since<self.focus_seconds:
                bound=self.prefill_capacity_bound
                # Native DP prefill throttling skips in-flight prompt chunks
                # but still executes the ordinary running-request decode loop.
                # The separate time limit here guarantees a full release step.
                self.prefill_capacity_bound=False
                try:return super().schedule(throttle_prefills=True)
                finally:self.prefill_capacity_bound=bound
            self._stream_since=now
        else:self._stream_since=None
        return super().schedule(throttle_prefills=throttle_prefills)
    def update_from_output(self,scheduler_output,model_runner_output):
        if self.retry_steps and scheduler_output.scheduled_spec_decode_tokens:
            index=model_runner_output.req_id_to_index;rows=model_runner_output.sampled_token_ids
            if rows is not None:
                for rid,proposed in scheduler_output.scheduled_spec_decode_tokens.items():
                    obj=self.requests.get(rid);loc=index.get(rid)
                    if obj is None or loc is None or not proposed or loc>=len(rows):continue
                    n=len(rows[loc])
                    if n==0:continue
                    key=(rid,id(obj))
                    misses,until=self._recent_drafts.get(key,(0,0))
                    if n>self.num_sampled_tokens_per_step:
                        self._recent_drafts.pop(key,None)
                    else:
                        misses+=1
                        if misses>=5:
                            until=self.current_step+self.retry_steps;misses=0
                        self._recent_drafts[key]=(misses,until)
            if len(self._recent_drafts)>len(self.requests)+256:
                self._recent_drafts={k:v for k,v in self._recent_drafts.items() if k[0] in self.requests and id(self.requests[k[0]])==k[1]}
        return super().update_from_output(scheduler_output,model_runner_output)
    def _update_after_schedule(self,output):
        if self.retry_steps and output.num_spec_tokens_to_schedule and self._recent_drafts:
            # DSpark still writes context K/V on K=0. Retry after a bounded
            # interval or immediately when a new productive request joins.
            rows=output.num_scheduled_tokens
            active=[(rid,r) for rid in rows if (r:=self.requests.get(rid)) is not None
                    and r.num_computed_tokens+rows[rid]>=r.num_prompt_tokens]
            if active and all(self._recent_drafts.get((rid,id(r)),(0,0))[1]>self.current_step for rid,r in active):
                output.num_spec_tokens_to_schedule=0
        return super()._update_after_schedule(output)
