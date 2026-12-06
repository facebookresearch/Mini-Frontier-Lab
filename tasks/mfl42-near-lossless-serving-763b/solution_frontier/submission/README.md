# DeepSeek-V4.1-Flash-1017 on one 8-GPU node: what changed, why, and what was measured

The service is still the installed vLLM 0.33.0 with the checkpoint's own weights and formats (MXFP4 routed experts,
MXFP8 dense layers, FP8 Engram tables, the fp8_ds_mla KV cache). There is no `prepare.sh`. Everything is `serve.sh`
flags plus rewrites of a few vLLM modules at import time (`python/sitecustomize.py` + `python/dsv41_patches.py`,
written to an overlay under `SCRATCH_DIR`; every rewrite checks that its anchor text occurs exactly once, so a
different vLLM fails loudly instead of being patched wrongly). The only thing compiled is DeepGEMM's JIT kernels, from
the installed sources into `SCRATCH_DIR`, as vLLM itself does.

The starting point was the current solution (recipe 1 in `/app/context`, graded 1.704 x on H100 and 1.66 x on H200).
This version keeps all of it and adds exact (distribution-preserving) serving changes, used on 8 x H200. On
8 x H100 the service runs recipe 1's settings, the ones measured and graded on H100. `serve.sh` picks the profile from
the GPU memory `nvidia-smi` reports (>= 120 GB: H200 profile; `DSV41_PROFILE=h100|h200` overrides).

## The one change to the numerics (unchanged from recipe 1)

Speculative decoding with the checkpoint's built-in DSpark drafter (`mtp.0-2`), probabilistic drafts, and a lenient
acceptance test: a draft token x is accepted with probability min(1, 1.5 p(x) / q(x)) instead of min(1, p(x) / q(x));
a rejected position is resampled from the usual residual max(0, p - q). p is the target distribution after the
request's own sampling settings (temperature, top-k/top-p/min-p, penalties, logit bias), so tokens they exclude are
never accepted, no token's probability can grow by more than 1.5 x, and greedy requests keep the exact argmax test. It
is one line of the installed Triton rejection-sampling kernel (patch 5 in `dsv41_patches.py`; `DSV41_LENIENT=1.0`
gives the exact test). The factor is the same for every request; nothing depends on what a request asks.

Nothing else changes what the model computes: no weight, format, precision, KV-cache or pruning change. Every
addition below is exact: it changes speed, not the distribution replies are sampled from.

## New in this version (8 x H200 profile)

1. **5 drafts per request at every load, with adaptive verification** (`enable_adaptive_verification`: the drafter's
   confidence head and profiled step-cost curves decide per step how many of each request's drafts are verified;
   exact). Recipe 1 used 5 drafts up to 32 requests, 3 up to 160 and none above. On H200 drafting at high load pays:
   256 concurrent reasoning requests ran at 10,184 tok/s against 8,506 tok/s with no drafts above 160 requests, and
   512 at 11,996 against 11,530 with no drafts above 256 (A/B on one server through a development switch).
2. **`--max-num-seqs 512`** (recipe 1: 256; the stock service: 1,024).
3. **Batch-sharded sampling** (`--enable-batch-sharded-sampling`, Model Runner V2 forced with
   `VLLM_USE_V2_MODEL_RUNNER=1`, since vLLM would otherwise not pick it with this option): each tensor-parallel rank
   samples and verifies its own slice of the requests instead of every rank doing the whole batch over the
   129,280-token vocabulary. +0-2 % on every replay cell; the sampler calibration test (below) stays exact.
4. **Indexed Humming MoE GEMM** (`VLLM_HUMMING_MOE_GEMM_TYPE=indexed`; with expert parallelism vLLM picks
   grouped_contiguous).
5. **PIECEWISE CUDA graphs for prompt and mixed steps up to 4,096 tokens** (recipe 1: 1,024), FULL graphs for every
   verification batch up to 512 requests; the KV cache still holds 12.6M tokens (14.6M with recipe 1's graphs).
6. **Step budget for bursts of short prompts**: 8,192-token steps while every prompt that is waiting or prefilling has
   at most 4,096 tokens of work left after its prefix-cache hit and all of them together at most 24,576; 16,384
   otherwise (`python/dsv41_sched.py`; only token counts are used). When a few dozen short prompts arrive at once
   (64 reasoning jobs starting together), half of them get their first token after one short step instead of one long
   one: median first-token time 0.27 s against 0.40-0.44 s with 16,384-token steps only (stock: 0.31 s), same
   throughput. Long prompts and bigger bursts get the 16,384-token steps, which prefill about 10 % faster than 8,192
   (a 64K-token prompt: 1.11-1.14 s against 1.22-1.25 s); with 256 short prompts at once the median first token came
   after 1.09 s (1.01 s with 16,384-token steps only, stock 1.09 s).
7. **DeepGEMM paged-MQA metadata kernels compiled before the engine starts.** DeepGEMM JIT-compiles this indexer
   scheduling kernel per decode-row count (multiples of 32); vLLM compiles only the counts its CUDA graphs capture, so
   any other count that a mixed prompt/decode step produced was compiled in the middle of serving (about 2 s on every
   rank). `python/dg_precompile.py` compiles all of them (96 kernels up to 3,072 rows on H200, 48 up to 1,536 on
   H100) into vLLM's JIT cache, one process per GPU, in about 28 s before vLLM is launched; the cache entries are the
   same ones vLLM builds (same hashes).
8. **Warm-up** extended to the H200 batch sizes (up to 512 concurrent requests, decodes next to prompt chunks of every
   size, logprob / prompt-logprob / logprob-token-ID / echo / beam-search requests), still behind the /health gate.
   In the final runs vLLM's JIT monitor reported at most one Triton compilation during the replays (one kernel, once,
   in the 256-session agentic replay); the first logprob or beam-search request of a new shape can still compile a
   sampler kernel once.

Kept from recipe 1 on both profiles: tensor parallel 8 with expert parallelism, the lenient acceptance, the scheduler
rules (short waiting prompts first with a token hold-back while a long prompt prefills; at most 3 drafts after a step
with prompt work), the 160 MiB NVLink-multicast all-reduce ceiling, the TP-sharded prefill indexer from 1,024 rows,
the drafter loader that opens only the files with mtp.* tensors, NUMA pinning of the GPU workers,
`--max-model-len 262144`, and the API patches (min_p and logit_bias with speculative decoding, exact-ID logprobs on
the verification path). The H100 profile also gets the DeepGEMM pre-compile (it only fills the JIT cache).

## Tried and dropped (measured on this node)

- A plain smaller step budget (8,192 tokens whenever at most 96 requests are in the system): agentic replay 1,575
  against 1,660 tok/s with 16,384-token steps, long-document first-token times worse. Replaced by item 6.
- Draft sharpening (the drafter's logits multiplied by s before it samples; exact for any s, since the cached q is the
  sharpened one): mean accepted length 3.29 -> 3.35 at s = 1.3 on reasoning prompts, nothing measurable on agentic
  ones. The hook stays in the code at s = 1 (a no-op).
- Expert-parallel load balancing (`--enable-eplb`, 16 redundant experts): real long documents route unevenly
  (balancedness 0.55-0.66 per prefill step), but rebalancing did not speed up the long-document replays (172-177 tok/s
  against 173-185) and cost 5 % on the 8-user reasoning replay.
- No cap on drafts after prompt steps: +0.5 to +3 % on agentic replays with a worse first-token p95; kept the cap of 3.
- Bigger CUDA graphs for prompt steps: a 4,096-token prompt (in a graph) and a 4,352-token prompt (eager) took the
  same time per token (0.094 s and 0.100 s): prompt steps are GPU-bound.

## How it was measured

All numbers are from this node (8 x H200) with `/app/traffic/replay.py` (the grader's client: token-ID prompts,
streamed, temperature 1.0, top-p 1.0, reply lengths pinned with `min_tokens = max_tokens` and `ignore_eos`). Cells
are subsets of the recorded dev traffic, re-salted for every run with a distinct token after BOS per session so no
run reuses another run's prefix cache (`tests/bench/make_cells.py`, `tests/bench/make_dup.py`, `tests/bench/cell.sh`):

- reason16: 16 reasoning sessions, replies capped at 3,000 tokens, 8 in flight; reason64: 64 sessions, replies capped
  at 1,500, 64 in flight; reason256: the 76 sessions 4 times (256), replies capped at 1,200, 256 in flight;
- agent16: 16 agentic sessions, first 12 turns, 16 in flight; agent64: 61 other sessions, first 6 turns, 64 in flight;
  agent256: the 77 sessions 4 times (256), first 3 turns, 256 in flight (the first turns of all of them at once);
- long8: 20 long-document sessions, 8 in flight; long32: the other 57, 32 in flight.

Every server, the stock one included, was started the same way and measured right after its start-up; the stock
service is `git show HEAD:serve.sh` of `/app/serving` (no warm-up of its own). The final run below was started as an
unprivileged user (`vllm`) from an empty `SCRATCH_DIR`; it answered `/health` 200 after 11 min 11 s (model files in
the page cache; on a cold node add the extra read time, about 3 minutes on H200 for the stock service).

### Results (final configuration, as delivered; stock and recipe 1 measured the same way on this node)

| cell | stock tok/s | recipe 1 tok/s | this tok/s | this / stock | this / recipe 1 | TTFT p50 s (stock / this) | TTFT p95 s (stock / this) | TPOT p50 ms (stock / this) |
|---|---|---|---|---|---|---|---|---|
| reason16, 8 in flight | 774 | 1,596 | 1,625 | 2.10 | 1.02 | 0.103 / 0.064 | 2.37 / 0.20 | 8.2 / 3.5 |
| agent16, 16 in flight | 675 | 1,501 | 1,595 | 2.36 | 1.06 | 0.122 / 0.097 | 1.65 / 1.45 | 13.0 / 5.0 |
| long8, 8 in flight | 136 | 184 | 184 | 1.35 | 1.00 | 2.156 / 1.601 | 5.07 / 5.33 | 76.5 / 63.9 |
| reason64, 64 in flight | 3,476 | 5,458 | 5,874 | 1.69 | 1.08 | 0.313 / 0.269 | 0.49 / 0.50 | 15.2 / 7.7 |
| agent64, 64 in flight | 1,119 | 2,055 | 2,239 | 2.00 | 1.09 | 0.167 / 0.200 | 8.93 / 7.68 | 30.8 / 13.9 |
| long32, 32 in flight | 139 | 174 | 174 | 1.25 | 1.00 | 8.113 / 2.236 | 36.26 / 29.41 | 146.8 / 75.1 |
| reason256, 256 in flight | 7,353 | - | 10,374 | 1.41 | - | 1.087 / 1.089 | 1.63 / 1.70 | 29.1 / 18.2 |
| agent256, 256 in flight | 1,379 | - | 2,060 | 1.49 | - | 2.787 / 0.813 | 45.52 / 44.10 | 87.5 / 71.6 |

- Geometric mean of output tokens per second against the stock service: 1.75 x over the six cells also run with
  recipe 1 (recipe 1: 1.68 x on the same cells, which matches its 1.66 x grade on H200), 1.67 x over all eight; this
  service against recipe 1: 1.04 x on the six (+6-9 % on the agentic and 64-request cells, +2 % on reasoning with 8
  users, unchanged on long documents, whose prefill is GPU-bound). No request failed in any run.
- Runs of the same configuration varied by about 1-4 % in throughput (e.g. agent16 1,595-1,657 tok/s over five
  starts).
- First-token and streaming times: time per output token is lower than the stock service's in every cell (1.2-2.6 x
  faster). Median first-token time is lower or equal everywhere except agent64 (0.200 s against 0.167 s: with 64
  sessions running, a verification step of 5 drafts per request is longer than a plain decode step, and a new turn
  waits for the step in flight; recipe 1: 0.222 s on the same cell). p95 first-token times are within 5 % of the
  stock service's or better (long8 5.33 against 5.07 s, reason256 1.70 against 1.63 s; both are set by the initial
  burst, when every session's first prompt arrives at once).
- The long-document cells are bounded by prefill (about 58K tokens/s on a 64K or 128K-token prompt with
  16,384-token steps, 53K with 8,192); their gains come from the 16,384-token steps, short follow-up questions going
  first, and speculative decoding of the answers.
- Start-up as delivered (unprivileged user, empty `SCRATCH_DIR`): 28 s of DeepGEMM pre-compile, API up after 9.5 min,
  /health 200 after 11 min 7-19 s over four starts, including about 100 s of warm-up (model files in the page cache).
- The H100 profile (recipe 1's settings with this tree's scheduler, patches, pre-compile and warm-up) was started on
  this node with `DSV41_PROFILE=h100`, unprivileged, from an empty `SCRATCH_DIR`: /health 200 after 9 min 13 s, the
  38 API requests all 200, reason16 1,565 and agent16 1,516 tok/s (recipe 1 on this node: 1,596 and 1,501). It was not
  run on H100 hardware here (none available); recipe 1's own runs on H100 measured its memory there.

## Answer quality

The only change to what the model computes is the lenient acceptance (factor 1.5), the same as recipe 1, whose
attempt checked it with 8 samples per item on these sets and whose code passed the grader's quality checks;
everything added here is exact. Checked again on this node with `/app/evals/run_evals.py` (temperature 1.0, top-p 0.95, each item's thinking
setting, effort and length limit), 2 samples per item per run, compared item by item (`tests/bench/cmp_evals.py`,
bootstrap 95 % intervals):

| run (2 samples per item) | GSM8K (1,319 items) | MMLU-Pro val. (70) | BFCL java/js (150) |
|---|---|---|---|
| stock service | 0.8184 | 0.8143 | 0.5600 |
| this service with the exact test (`lenient 1.0`) | 0.8173 | 0.8071 | 0.5567 |
| this service, lenient 1.5 (before batch-sharded sampling) | 0.8256 | 0.8357 | 0.5600 |
| this service, lenient 1.5, batch-sharded sampling | 0.8192 | 0.8000 | 0.5800 |
| this service as delivered (final configuration) | 0.8173 | 0.8214 | 0.5633 |

- Delivered service against the stock service: GSM8K -0.11 points [-1.14, +0.95], MMLU-Pro +0.71 [-2.86, +4.29],
  BFCL +0.33 [-2.33, +3.00].
- The three lenient-1.5 runs pooled (6 samples per item) against the stock service: GSM8K +0.23 [-0.64, +1.11],
  MMLU-Pro +0.48 [-3.57, +4.52], BFCL +0.78 [-1.67, +3.11]; against the exact test on this server: +0.34, +1.19,
  +1.11 points (all intervals include 0). Mean reply lengths stay within about 5 % of the stock service's.
- Sampler calibration (`tests/calib.py`: 96 continuations of 256 tokens at temperature 1 with the target's top-20
  logprobs at every position; how often the sampled token is the rank-r token against the summed rank-r
  probabilities, 24,576 positions): with the exact test (batch-sharded sampling on) every rank is within noise
  (max |z| 1.98 over 7 rank bins); with factor 1.5 the top-1 rate is 0.828 against an expected 0.823 (z +2.5), the
  other bins within 0.3 points. Greedy requests are exact argmax (`tests/func.py`: 0 of 412 positions differ).
- With the exact test the same server is about 2-13 % slower (reason16 1,462 against 1,645 tok/s, agent16 1,539
  against 1,646, reason64 5,340 against 5,822, agent64 2,199 against 2,239), i.e. about recipe 1's level.

## API

Same flags, tokenizer mode, parsers, defaults and endpoints as the current service. `tests/api_params.py` (38
requests: every sampling option, n/best_of, logprobs and prompt logprobs, logprob token IDs, echo, beam search, stop
strings and IDs, allowed/bad words, truncation, structured outputs, streaming, chat with thinking, reasoning effort,
tools, logprobs) returns 200 on all of them; `tests/func.py` (greedy = argmax, logit_bias forcing and banning, min_p,
a 262,144-token request, a chat tool call, a chat with thinking) and `tests/logprob_ids.py` (logprob token IDs on the
verification path, sampled-token logprobs against prompt scoring, beam search) pass. Structured outputs on
`/v1/completions` behave as on the stock service (with the deepseek_v41 reasoning parser the grammar only starts
after the reasoning section, as in the stock engine).

## Files

- `serve.sh`: profile selection, flags, the DeepGEMM pre-compile, the warm-up launcher.
- `python/sitecustomize.py`, `python/dsv41_patches.py`: the import-time rewrites (1 min_p/logit_bias with speculative
  decoding, 2 drafter loader, 3 all-reduce ceiling, 4 NUMA pinning, 5 lenient acceptance, 6 scheduler budget
  hold-back, 7 exact-ID logprobs on the verification path, 8 the draft-sharpening hook, a no-op at s = 1).
- `python/dsv41_sched.py`: the scheduler. `python/dsv41_dev.py`: the run-time values of the lenient factor and the
  sharpening factor (read once from the environment; `DSV41_DEV_FILE`, unset in the service, was the development
  switch used for the A/B runs above, like `DSV41_CTL` for the scheduler). `python/dg_precompile.py`: the DeepGEMM
  pre-compile. `python/warmup.py`, `python/warmup_gate.py`: warm-up and /health gate. `python/dsv41_affinity.py`:
  NUMA pinning.
- `tests/`: the checks above and the benchmark helpers (they expect the `/app/work` layout of this run); the service
  does not use them.
