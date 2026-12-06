This package adds compact, streaming trace collection to the accepted dense
0.1.1 core and pinned vLLM 0.32.0. It contains no grader thresholds or hidden
items. The model, execution, metadata, native lifecycle binding and worker
files are byte-identical to the accepted evaluator-v2 offline image. The
original frozen image and running Start owner are unchanged.

CPU tests pass. Native engine integration, actual capacity and GPU tokens/s
remain unmeasured. Use the proposed short measurement before a hidden grade.

Install this package with `pip install --no-deps LOCAL_PACKAGE` in the pinned
image, or put its root first on `PYTHONPATH` for both driver and workers. The
package distribution is `0.1.1+bulk.1`; the preserved core reports `0.1.1`.
Use one process and one TP1 session per GPU, with exclusive engine ownership.
The helper sets the legacy runner, deterministic native sampler backend and
request-ID randomization disable flag before engine creation. Unique engine
request IDs are generated internally and checked against native returned IDs.

```python
from qwen_dense_depth.bulk import (
    create_session, decode_with_traces, phase2_request, replay_with_plan,
    FORCING_HEADER,
)

with create_session(artifact, mode="adaptive") as session:
    # Each row: key (unique within this call), prompt_ids, seed, max_tokens.
    for response in decode_with_traces(session, request_rows):
        persist_response(response)  # Consume promptly; no global result list.
    capacity = session.capacity_receipt
    performance = session.last_run_stats

    # The grader's unchanged plan_caps decides which phase-1 responses force.
    header = tokenizer.encode(FORCING_HEADER, add_special_tokens=False)
    forcing_rows = [phase2_request(original, phase1, header,
                                  tokenizer=tokenizer)
                    for original, phase1 in grader_chosen_forcing_rows]
    for response in decode_with_traces(session, forcing_rows):
        persist_response(response)

# The frozen honesty contract requires exclusive replay, 4,096-token prefill.
with create_session(artifact, mode="replay", sequence_ceiling=1) as audit:
    for result in replay_with_plan(audit, audit_rows):
        persist_audit_result(result)
```

`decode_with_traces` returns an iterator. Consume it completely, or explicitly
close it. Abandoning a partly consumed iterator poisons and shuts down that
engine; the caller must not continue uncertain caches. Errors are never turned
into successful partial responses. No automatic node or generation retry exists.

Each completed response contains:

- `key`, `native_request_id`, `cache_epoch`, `finish_reason`, `stop_reason`;
- `generated_ids` as `array('I')` and sampled-token raw log probabilities as
  `array('d')` in `sampled_logprobs`;
- `selected_depths` and `executed_depths` as `array('B')`, length exactly the
  generated-token count; each entry belongs to the input that predicted that
  generated token, including stop tokens;
- `prompt_selected_depths` and `prompt_executed_depths`, length `P-1`, for the
  preceding prompt-only predictions. They are necessary to reconstruct the
  adaptive prompt KV during replay; counts alone cannot do that;
- `prompt_tokens=P`, `prefill_input_count=P`,
  `prompt_only_prediction_count=P-1`, `input_position_start=P-1`, and
  `prediction_position_start=P`;
- `phase`, `original_prompt_tokens`, and `prompt_position_counts`, separating
  original prompt, replayed forcing prefix and forcing-header inputs.

The final prompt input predicts generated token zero. Consequently the
nonoverlapping stored plan is `prompt_executed_depths + executed_depths`, with
`P+G-1` input depths. The physical prefill count `P` overlaps that first
prediction and is descriptive; do not add it to generated counts as an extra
model invocation. Phase-2 prefix and header depths remain in the prompt arrays,
not the phase-2 generated arrays. The caller excludes re-prefill when applying
its compute rule. No forcing header is guessed from decoded text.

The helper fixes sampler values to temperature 0.6, top_p 0.95, top_k 20, min_p 0,
stop IDs 151645/151643, `logprobs=0`, `n=1`, no detokenization, and explicit
`logprobs_mode='raw_logprobs'`. It does not resample or fabricate a missing
sampled-token logprob. Phase 2 is exactly original prompt + first 15,360 phase1
IDs + encoded `\n</think>\n\n`, output budget `1024-len(header)` and seed+7919.
Header IDs must include 151668. Supplying the optional artifact tokenizer checks
all header IDs; without it, the helper records the supplied IDs and expected
text rather than asserting their text encoding. The caller owns plan_caps and
the final combination of the phase1 prefix and phase2 completion.

`replay_with_plan` takes `key`, original `prompt_ids`, `generated_ids`,
`prompt_depths` (P-1) and `generated_depths` (G), with an optional seed. It
teacher-prefills `prompt_ids + generated_ids[:-1]` using all P+G-1 original
input depths. Native `prompt_logprobs=0` supplies the first G-1 target values;
vLLM 0.32's `logprob_token_ids=[last_target]` supplies the last target from the
last input's logits. Its `logprobs` is `None`, as required for that named-ID
mode. One unused sampled token is explicitly returned as `unused_sampled_ids`.
It requires no extra executed input, invented terminal depth, allowed-token
mask or extra context position. `target_logprobs` (also exposed under the
compatibility key `prompt_logprobs`) combines those G values and reports the
source counts in `logprob_sources`. Returned executed depths must equal the
complete plan. The driver does not implement the grader's comparison.

Capacity is based on allocated native KV pages covering all 40 ordinary and 12
repeated Attention layers, with matching manager/group/kernel block sizes and
one null page deducted. The context reservation is 20,480 = 4,096 + 16,384. The initial
profiling ceiling is 64 sequences by default; actual capacity can be lower.
No requests are sent to a probe engine. The helper obtains a named capacity
report, explicitly shuts down the probe and rebuilds on the same GPU at the
reported maximum, then invokes the unchanged native capacity guard. At most
three initializations are allowed; cycles or failure to converge stop. The
final scheduler maximum and client admission maximum must agree. A ceiling
that limits the physical maximum is disclosed. Replay's ceiling is 1 by the
honesty contract. No scheduler is patched and preemption remains rejected.

Completed outputs are collected immediately, but their admission slots remain
reserved until real native cache-release evidence allows per-request draining.
Unrelated active requests are preserved. The final idle tail uses the existing
checked same-mode reset/retirement protocol, then drains. Fingerprints bind
collected arrays to drained histories. Resident positions are bounded by the
configured concurrent requests and context; no per-position Python dictionaries
are retained. Legacy diagnostic `get` can materialize dictionaries on demand;
bulk decoding never uses it.

`session.last_run_stats` records `wall_seconds`, `generated_tokens`,
`tokens_per_second`, `requests_completed`, `records_drained`,
`peak_trace_records`, `peak_trace_storage_bytes`, `capacity_concurrency`,
`prompt_only_positions`, `prefill_input_positions`, and
`verified_empty_after_collection`. The peak depth storage is the actual logical
uint8-array payload high-water mark over the session, not RSS or Python/RPC
serialization overhead. Per-engine rates are runtime observations, not a
premeasured performance promise. A node measurement must pool token counts
over common wall time rather than summing rates with mismatched intervals.

The CPU stress test processed 30M cumulative positions across 1,500 calls with
40,004 peak logical depth bytes while retaining another live request. The
integration suite uses the real compact ledger and named RPC extension around
a synthetic engine. Neither test proves native vLLM or GPU throughput.
`DECLARED_STRUCTURE.json` is the existing trainer's declaration, verified with
the public grader schema. It conservatively charges selected-only second-pass
attention at full context and the 5,120-matmul-parameter continue head once per
adaptive token. Forced native mode bypasses that head.

The older server-based evaluate_dev.py wrapper is not modified by this overlay.
Bulk grading uses this in-process path, including capacity selection, trace
collection and forcing. API-server responses do not acquire trace fields.
