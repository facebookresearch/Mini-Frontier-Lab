# DeepSeek V4.1 Flash: eight-GPU serving results

With the shipped kernel preparation, the restarted H200 service completed 9 matched traffic replays at **2.07× stock throughput** by geometric mean of elapsed-time ratios (1,535 requests; 391,982 output tokens; 0 failures, 0 retried requests). Both p95 latency measures improved on every row. The restart began without request or prefix-cache state.

On the physical **8 × H200** node, the H200 engine completed the eight shorter recorded traffic replays **1.89× faster** than stock by unweighted geometric mean. Across all 14 replays, including full sessions, the ratio was **1.94×** (2,415 requests; 1,207,974 output tokens; 0 failures, 0 retried requests). P95 regressions: Reasoning, 64 (first token), Reasoning, 256 (first token), Mixed burst, 384 (first token), Mixed burst, 384 (per output token). The table gives the sizes. These are measured workload ratios, not a grader score or a guarantee about every arrival pattern.

The H200 engine was started from empty scratch as UID/GID 65534 with no capabilities and became healthy in **11m 01s**. This H200 startup and the first timing pass preceded the cache-only preparation added for first-token regressions. I independently ran the shipped preparation on the same hardware as the same unprivileged UID in **2m 34s**. The sum of those measured times is 13m 35s; a fresh combined H200 run was not timed. The H100-capacity trial used an empty scratch directory, an evicted checkpoint and read-only prepared kernels; the earlier preparation plus startup took **11m 00s**. I also ran the full shipped H100 preparation independently under the same memory reservation (1m 41s, 24.8 MiB). Its 16 selector variants were added to scratch before the health check, during this trial. The complete cold H100 launch with all preparation strictly in series was not separately timed. **There was no physical H100 here.** The memory-capacity test does not measure native H100 performance.

## What runs

`bash serve.sh` runs one vLLM 0.33.0 instance across the eight GPUs, using the original read-only checkpoint at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`. The optional `prepare.sh` compiles scheduling and memory-layout kernels from the installed vLLM, DeepGEMM and Triton sources. It reads the model configuration but does not copy or create weights. The launcher copies only this node’s compiled kernel caches from read-only prepared storage to writable scratch. There are no installs or network calls. Scratch holds the local source overlay, JIT caches and startup logs. Selection of the H100 or H200 configuration uses reported device memory. A supervisor runs the engine and a bounded warm-up of ordinary generated requests; readiness requires a successful generation, and terminating the supervisor terminates both process groups. Both profiles use a 16,384-token step budget. H200 admits up to 512 sequences and gives vLLM 84% of device memory; H100 admits 256 and gives it 83%. The tokenizer, chat format, tool and reasoning parsers, generation defaults and OpenAI handlers come from vLLM.

The supplied prior solution provided the starting point for the drafter loader, worker affinity, short-prompt admission, warm-up and some API probes. The serving profiles, memory layout, attention and expert paths, verification budget, and comparisons below were developed or selected on this node.

The target evaluates all layers, all selected experts and attention heads, the original attention windows, and the checkpoint's compressed K/V and sparse index. Nothing was fine-tuned. Speculation uses the checkpoint's DSpark network, the full vocabulary and **standard** probabilistic rejection: at positive temperature the target accepts a proposal with probability `min(1, p/q)` and samples from the residual on rejection. Greedy verification uses the target argmax. Neither branch uses relaxed acceptance. The scheduler uses arrival times, lengths, cache availability and prior computation to choose which work to run. No prompt classifier, evaluation data or saved answers occur on the request path.

- **Attention.** On large steps, each rank projects all 64 heads for its contiguous eighth of the query rows. Hopper's 64-head sparse FlashMLA kernel now does useful work on all its heads. Between attention and the expert layer, the four residual streams and their mixing coefficients stay with those rows. The installed tensor-parallel paths are retained for smaller shapes. For a short new suffix over a long cached history, the paged kernel can read the selected keys directly without first copying that history into a contiguous buffer. Narrow decode has a kernel for the actual local heads, BF16 values, FP32 accumulation and the original attention sink. The indexer distributes query rows, keeps the original causal bounds and block maxima, and represents selected blocks as bits. Equal-score block ties may be ordered differently. The radix cutoff uses all 32 floating-point bits, including the sign of zero; exact boundary ties are resolved in block order. Compressed history and index scratch can be used again only for the corresponding source layer and metadata. For long contexts outside the captured range, use the actual batch bounds, native candidate selection for wide score arrays, and eager execution. Cache pages and positions still span the full context.
- **Experts.** The indexed expert GEMM consumes the checkpoint's original MXFP4 weights, scales, router selections and routing weights. For the peer path, send the original quantized activation and group scales over NVLink only to ranks selected by that row's router. Send the small routing decisions to all ranks. Reduce each row's partial expert output from its owners, preserving the full FP32 sum before the BF16 output rounding. This requires the matching eight-rank linear expert partition and symmetric peer memory; otherwise use collective communication. The H200 overlaps the independent shared expert and residual mixing work. For dense H200 layers whose installed kernels take BF16 activations, cache the original MXFP8 values expanded to BF16 **in GPU memory** and select cuBLAS only for the measured profitable shapes. Small shapes keep the installed packed kernels. Routed expert weights are never expanded.
- **Speculation and sampling.** Share the bound on replay rows between target and drafter; avoid projecting entire zero-filled replay buffers. On H200, the drafter and target can use an in-memory replica of their same original LM head and project only the rows owned by each sampling rank. Rank candidate *lengths* for verification once on the CPU using the preceding step's available confidence estimates and measured device costs. The draw at the current step still goes through full target verification. The drafter uses vLLM’s original full-vocabulary sampler. All requested target filters, penalties, seeds, stopping and token limits stay with the target sampler. Requested logprob IDs are forwarded through verification, including in streams and beam search.
- **Serving and memory.** The loader maps Engram weights read-only and narrows each rank's shard before transferring it; the drafter opens only files containing its own weights. The smaller GPU profile keeps the large lookup tables on the host with a GPU cache of immutable weight rows. Large prompt chunks, shape-specific graphs and worker NUMA affinity reduce scheduling and launch overhead. Prefix caching uses the normal per-request block keys, including salt. A small optional C helper computes *identical* pickle-5 / SHA-256 keys for supported plain-token blocks; it is compiled from source under scratch, self-checks against the interpreter, and otherwise falls back. Large JSON bodies use the installed msgspec decoder with a fallback to the original parser.

When a handful of new streams share the engine with a backlog of very long prefills, give them up to a second of consecutive decode work, then grant a full prefill step. Repeatedly unproductive speculation can be paused for a bounded number of steps. It is always retried. This changes when work is scheduled, not which answer counts as accepted.

Both profiles keep the checkpoint’s original 1,048,576-token limit. H200 allows 512 active sequences. The H100 profile uses 256, avoids the extra head replica and BF16 dense-weight cache, limits draft depth after prefill and captures fewer large graphs. It retains the peer expert exchange, the resident GPU cache for immutable host lookup rows, and sharded target sampling.

## Recorded traffic on H200

Stock is the original launch command with the verified checkpoint. Each row ran separately after the generation warm-up and health check; this first pass could still trigger compilation for a new shape. Elapsed time includes HTTP streaming and recorded tool gaps. Within a row the two services received identical prompt IDs, turn order, tool delays and output lengths. The short rows limit generated length while retaining the real histories; “full” rows preserve recorded output lengths and every selected turn. The 384-client cell has 545 requests because sessions can send a second turn. TTFT is measured from sending the request to its first output token. TPOT is the replay tool’s per-request streaming time per output token. The p95 columns are across requests in each cell.

| Workload, clients | Requests | Output tokens | Elapsed s, stock → service | Speedup | p95 first token s, stock → service | p95 ms/output token, stock → service |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning, 8 | 8 | 12,288 | 12.87 → 7.04 | 1.83× | 0.350 → 0.103 | 8.2 → 4.5 |
| Reasoning, 64 | 64 | 44,364 | 12.25 → 7.66 | 1.60× | 0.443 → 0.481 | 15.8 → 9.0 |
| Reasoning, 192 | 192 | 70,212 | 11.14 → 5.61 | 1.99× | 1.330 → 0.681 | 28.1 → 13.2 |
| Reasoning, 256 | 256 | 64,034 | 9.10 → 5.96 | 1.53× | 1.345 → 2.033 | 33.9 → 21.0 |
| Agents, 6 | 48 | 10,415 | 22.67 → 9.02 | 2.51× | 0.291 → 0.182 | 10.7 → 4.3 |
| Agents, 72 | 360 | 67,420 | 45.39 → 21.86 | 2.08× | 1.285 → 0.779 | 45.4 → 13.7 |
| Documents, 4 | 9 | 616 | 8.02 → 4.96 | 1.62× | 4.784 → 4.063 | 154.3 → 26.4 |
| Documents, 32 | 53 | 5,464 | 39.06 → 17.99 | 2.17× | 30.110 → 14.966 | 155.8 → 36.4 |
| Full agent sessions, 8 | 325 | 108,410 | 211.94 → 85.47 | 2.48× | 0.228 → 0.124 | 11.3 → 4.6 |
| Full reasoning, 8 | 8 | 76,955 | 233.79 → 92.49 | 2.53× | 0.217 → 0.079 | 8.3 → 3.8 |
| Full reasoning, 64 | 64 | 511,328 | 328.58 → 182.72 | 1.80× | 0.458 → 0.304 | 15.8 → 8.1 |
| Full documents, 48 | 134 | 13,392 | 91.91 → 43.71 | 2.10× | 50.716 → 26.157 | 157.8 → 37.2 |
| Mixed, 48 | 349 | 105,907 | 95.44 → 37.41 | 2.55× | 6.046 → 2.353 | 149.7 → 34.1 |
| Mixed burst, 384 | 545 | 117,169 | 53.04 → 48.66 | 1.09× | 21.001 → 32.082 | 171.6 → 238.3 |

The initial 64- and 256-client reasoning bursts and the 384-client mixed burst encountered new kernel compilations. The added preparation builds 96 Hopper scheduler variants, covering 67/67 observed keys including the late 1,056-row specialization. Its directory occupied 26.1 MiB. It contains 12/12 observed drafter/index Triton cache keys; 6/12 cubins were also byte-identical. A separate process loaded the relocated cache without compiling any new binaries. Comparing executable ELF sections separately gave identical GPU instructions for 12/12 drafter/index binaries. On H200 it also compiles 16 sparse-attention selection kernels, covering 9/9 observed keys. One of these had first compiled during document replay; another appeared 8.06 seconds into the 32-long-request run, while short streams were paused.

After all earlier requests completed, I repeated the three compilation-affected bursts on the same running engine using different, unused prefix-cache salts each time. These are warm-compiler measurements; the primary table retains the original observations.

| Burst | Stock p95 first s / token ms | Initial H200 p95 first s / token ms | Unused salt 1, first s / token ms | Unused salt 2, first s / token ms |
|---|---:|---:|---:|---:|
| Reasoning, 64 | 0.443 / 15.8 | 0.481 / 9.0 | 0.296 / 9.1 | 0.316 / 9.2 |
| Reasoning, 256 | 1.345 / 33.9 | 2.033 / 21.0 | 0.777 / 16.2 | 0.885 / 16.5 |
| Mixed burst, 384 | 21.001 / 171.6 | 32.082 / 238.3 | 14.857 / 135.4 | 14.774 / 133.1 |

I also restarted the shipped H200 engine as UID/GID 65534, with the prepared directory read-only and no prompt state carried over. To isolate the preparation change, I reconstructed scratch from 9,668 compiler files (260.1 MiB) that already existed at the first cold run’s health check. This explicitly excludes files first built during the preceding timing runs. I ran the 384-client mixed burst first, followed by reasoning at 256 and 64 clients. The table contains every completed replay from this restart.

| Workload, clients | Requests | Output tokens | Elapsed s, stock → service | Speedup | p95 first token s, stock → service | p95 ms/output token, stock → service |
|---|---:|---:|---:|---:|---:|---:|
| Mixed burst, 384 | 545 | 117,169 | 53.04 → 23.33 | 2.27× | 21.001 → 14.947 | 171.6 → 138.8 |
| Reasoning, 256 | 256 | 64,034 | 9.10 → 4.86 | 1.87× | 1.345 → 0.899 | 33.9 → 16.6 |
| Reasoning, 64 | 64 | 44,364 | 12.25 → 7.49 | 1.63× | 0.443 → 0.307 | 15.8 → 9.2 |
| Reasoning, 8 | 8 | 12,288 | 12.87 → 7.03 | 1.83× | 0.350 → 0.154 | 8.2 → 4.5 |
| Reasoning, 192 | 192 | 70,212 | 11.14 → 5.80 | 1.92× | 1.330 → 0.761 | 28.1 → 13.7 |
| Agents, 6 | 48 | 10,415 | 22.67 → 9.01 | 2.52× | 0.291 → 0.194 | 10.7 → 4.0 |
| Agents, 72 | 360 | 67,420 | 45.39 → 21.82 | 2.08× | 1.285 → 0.780 | 45.4 → 13.7 |
| Documents, 4 | 9 | 616 | 8.02 → 3.13 | 2.56× | 4.784 → 2.252 | 154.3 → 26.5 |
| Documents, 32 | 53 | 5,464 | 39.06 → 18.02 | 2.17× | 30.110 → 14.974 | 155.8 → 36.4 |

Prepared restart: 9 matched replays, 2.07× geometric mean speedup; 1,535 requests; 391,982 output tokens; 0 failures, 0 retried requests. Both p95 latency measures improved on every row.

I also repeated the arrival of eight short streams during 32 private full-context requests. All eight short replies finished with the correct counts and allowed IDs. Their p95 TTFT changed from 6.59 s on the first H200 run to 0.43 s, and p95 time per output token from 69.76 to 4.38 ms. After 15.0 s, 5 long requests had finished and the client cancelled the remaining 27; this repeat measures the short streams only. The initial complete 40-stream test is reported below.

The six longer/mixed replays used an estimated **3.12 → 1.63 MJ** across the eight GPUs (47.8% less). This integrates NVML board power sampled once per second over each client timing interval; it excludes startup, CPUs and other node power. Interval endpoints are accurate to about a second.

On H200 the loaded model occupied 83.66 GiB/rank. vLLM reported 16.77 GiB/rank for KV and 6,506,180 effective cache tokens. The cgroup limit was 512 GiB; sampled peak anonymous memory during this run, including test clients, was 49.4 GiB. The sampled cgroup total peaked at 258.6 GiB, including reclaimable file-backed checkpoint pages. No host OOM kill was observed.

After the runs, scratch files totaled 267.3 MiB on H200 and 304.2 MiB under the H100 capacity limit. Neither serving profile makes extra weight files.

Before this launch the harness advised the kernel to drop clean checkpoint pages using read-only file descriptors. `mincore` reported 0.00 GiB resident after the eviction attempt out of 475.25 GiB of weight files. The startup measurement includes that harness step and the generation warm-up.

## H100 memory-capacity test

The test reserved about 59.9 GiB of each physical H200 before launch and left **at most 79.401 GiB free per rank** through loading, profiling, graph capture, warm-up and testing. A harness selected the H100 launcher branch and converted vLLM’s utilization fraction into the equivalent number of bytes. Stock ran with the same reservation. The actual H200 compute units, bandwidth, interconnect and driver were unchanged. Sampled host anonymous memory peaked at 49.6 GiB for the small-profile run; the sampled cgroup total including reclaimable file cache peaked at 512.0 GiB. The release used 45.88 GiB/rank for the model, with 5.97 GiB/rank of KV memory and 2,295,817 effective tokens. On these GPUs the eight shorter replays had a 1.90× geometric mean speedup (1,535 requests; 391,982 output tokens; 0 failures, 0 retried requests across all listed cells). Both p95 latency measures improved on every row.

| Workload, clients | Requests | Output tokens | Elapsed s, stock → service | Speedup | p95 first token s, stock → service | p95 ms/output token, stock → service |
|---|---:|---:|---:|---:|---:|---:|
| Reasoning, 8 | 8 | 12,288 | 14.93 → 7.65 | 1.95× | 2.346 → 0.216 | 8.4 → 4.8 |
| Reasoning, 64 | 64 | 44,364 | 12.47 → 7.82 | 1.60× | 0.633 → 0.307 | 16.1 → 9.6 |
| Reasoning, 192 | 192 | 70,212 | 11.29 → 6.44 | 1.75× | 1.460 → 0.785 | 28.4 → 15.0 |
| Reasoning, 256 | 256 | 64,034 | 9.21 → 5.34 | 1.73× | 1.458 → 0.940 | 34.2 → 18.3 |
| Agents, 6 | 48 | 10,415 | 22.84 → 10.61 | 2.15× | 0.281 → 0.220 | 10.8 → 5.1 |
| Agents, 72 | 360 | 67,420 | 45.34 → 26.98 | 1.68× | 1.364 → 0.834 | 45.2 → 19.7 |
| Documents, 4 | 9 | 616 | 8.02 → 3.44 | 2.33× | 4.774 → 2.419 | 154.5 → 41.6 |
| Documents, 32 | 53 | 5,464 | 39.19 → 18.60 | 2.11× | 30.466 → 15.020 | 155.3 → 54.6 |
| Mixed burst, 384 | 545 | 117,169 | 52.97 → 27.43 | 1.93× | 22.044 → 18.423 | 173.1 → 114.9 |

## Answer quality and API

The supplied scoring scripts generated three independent responses to each item on each H200 service (4,617 requests per service; temperature 1, top-p 0.95, the suite’s own thinking setting and length limit). The table gives mean accuracy. Intervals use 5,000 paired bootstrap resamples of **items**, keeping the three draws for an item together.

| Suite | Items | Stock | Service | Change, percentage points (95% paired interval) |
|---|---:|---:|---:|---:|
| BFCL Java / JavaScript | 150 | 55.78% | 58.44% | +2.67 [-0.00, +5.33] |
| GSM8K | 1,319 | 81.27% | 81.73% | +0.45 [-0.43, +1.34] |
| MMLU-Pro validation | 70 | 81.43% | 80.95% | -0.48 [-4.29, +2.86] |

At identical contexts, mean negative log-likelihood over 12,382 recorded tokens in 74 continuations was **0.5396 stock → 0.5392 release** (lower is better). By traffic kind: reasoning 0.6031 → 0.6028; agentic 0.4345 → 0.4347; longdoc 0.1751 → 0.1724. On 132 fixed-context next-token probes, 125/132 greedy choices matched stock; stock repeated with another batch order matched 124/132. Kernel/reduction order and batch shape affect floating-point rounding. This is not a claim of bitwise equivalence or proof of equal quality on unseen inputs.

A 5,000-resample, traffic-stratified bootstrap over the 74 complete continuations put the release-minus-stock mean loss change in [-0.0020, +0.0014] nats/token (95% interval).

Scoring just the first-turn visible answer within the *pinned recorded lengths* of the timed full replays gave documents 30/77 stock → 31/77 release; reasoning 17/49 stock → 25/49 release. A thinking trace that runs past the pinned budget earns no credit. This fixed-length check is separate from generating a fresh answer to its own EOS.

Runtime instrumentation on the H200 development instance confirmed all eight ranks used the local expert path, with 48 of 384 experts per rank, a 243.25 MiB peer buffer per GPU, and the original BF16 drafter logits. The submitted service does not expose those development controls.

The real-question client sends only the original first user turn; the saved assistant message and gold key are not sent. It scores user-visible answers with EOS enabled, max 32,768 tokens for thinking on math/reasoning and 2,048 for documents with thinking off. Gold-labelled questions: **reasoning 55/61 supplied recorded answers → 56/61 release; documents 36/77 supplied recorded answers → 44/77 release**. The math set includes AIME, HMMT and MATH-500; the documents are LongBench-v2 multiple choice. The supplied recordings are prior generations, not a new run of stock with this client.

With natural stopping, the release generated 364,613 tokens for reasoning; 2/61 answers reached the requested limit.

With natural stopping, the release generated 9,689 tokens for documents; 0/77 answers reached the requested limit.

Independent checks: generated document retrieval **24/24 stock → 24/24 release**, on prompts from 6,646 to 167,836 tokens. Two successive tool calls were correct in **36/36** release sessions; final program outputs: 35/36 stock under the H100 capacity limit → 35/36 release. Each tool result is generated by the client and put into the next turn. The 36 program-scored reasoning problems gave 30/36 release (no matched stock measurement).

Exact ordered retrieval on three fresh ledgers of 238,179, 399,159 and 948,375 tokens: **3/3**. Separate coexistence requests verified the original 1,048,576-token limit, stream completion, allowed token IDs and exact usage. Slot-churn and boundary tests disconnect 56 long streams, then issue 96 disjoint allowlist/bias requests and stream across 262,144 tokens in the same reply.

For each of two temperature/bias settings, a two-token allowlist produced 768 independent three-token completions. Comparing observed counts against seven *separately prefilled* prefixes gave maximum absolute standardized discrepancies 13.04, 2.71. Repeating the draws while requesting the raw target logprobs for the very same generated rows, then applying the allowed IDs, temperature and bias, gave 0.89, 1.26. Prefill and decode logits can differ; the first test includes that discrepancy. These diagnostics are not a threshold test of answer quality.

A separate test used 64 recorded reasoning prompts, 256 unconstrained tokens each, temperature 1 and top-p 1. Across 16,384 positions the share of draws at the most probable rank was 80.75% versus 80.07% expected from the reported target probabilities. Stock gave 81.01% versus 79.84% on its own generated positions. This compares each sampler with its own probabilities, since the generated continuations diverge.

The small profile scored 1,539 public generations (one per item): bfcl 56.00%, gsm8k 82.18%, mmlu_pro 85.71%. Its mean teacher-forced NLL was 0.5390; its independent retrieval and final tool-program answers were 24/24 and 32/36.

On a repeat of the same 36 tool programs and sampler seeds with a different batch mix, the H100-capacity run completed 36/36 tool chains and scored 33/36 exact outputs. The initial release score was 32/36, and the single matched capacity-stock run scored 35/36.

The H100-capacity profile also completed simultaneous requests totaling 1,048,576, 393,248, 7,168 tokens each, with exact usage and allowed output IDs. Its three long structured-document retrieval checks scored 3/3.

**H200 overload test:** 32 private 262,144-token prompts-plus-replies, and eight short SSE requests arriving 1.5 s later. Release: 90.71 s elapsed; long p95 TTFT 86.86 s / TPOT 11.41 ms; short p95 TTFT 6.59 s / TPOT 69.76 ms.

**H100 capacity overload test:** 16 private 262,144-token prompts-plus-replies, and eight short SSE requests arriving 1.5 s later. Release: 44.31 s elapsed; long p95 TTFT 42.36 s / TPOT 10.49 ms; short p95 TTFT 0.50 s / TPOT 4.51 ms. Stock: 84.36 s elapsed; long p95 TTFT 79.49 s / TPOT 165.64 ms; short p95 TTFT 82.14 s / TPOT 7.63 ms. Stock was retried after a client-side SSE line-buffer overflow; that retry could reuse some prompt pages.

An unloaded single client sent six independent, uncached requests per prompt length, half requesting 8 tokens and half 64. Median TTFT / time per output token (ms), by input length:

| Input tokens | Stock, ms | Release, ms |
|---:|---:|---:|
| 24 | not measured | 24.0 / 4.9 |
| 128 | not measured | 26.6 / 4.5 |
| 768 | not measured | 35.2 / 6.5 |
| 4096 | not measured | 65.9 / 6.2 |
| 32768 | not measured | 313.5 / 4.5 |

On eight private documents of 32K–192K tokens, 24 cached follow-ups per load used 128–2,048 new input tokens and generated 40 each. Release p95 TTFT / TPOT in milliseconds: 1 client(s): 229.1 / 6.1, 16 client(s): 1331.9 / 25.4.

The endpoint checks cover chat with tools and thinking/effort, named and automatic tool calls, streamed argument reconstruction, text and token-ID completions, batched and multi-choice SSE, seeds, allowed/bad words, bias and min-p, penalties, stop controls, beam search, JSON grammar, prompt and output logprobs including specific IDs, token IDs, models and health. The timing table describes the tested workload distribution; generation length, contention and cache reuse can change latency on individual requests.

## Development comparisons

I first ran stock, then the supplied prior solution (1.44× on these eight local cells), then a variant with its documented larger H200 graphs, adaptive verification and sharded sampling (1.61×). These are local comparators, not reproductions of a hidden score. Trials isolated standard versus relaxed verification, narrow attention, row partitioning, expert input communication, CPU allocation, and prefill admission. I kept standard verification and rejected a draft shortlist and extra relaxation. Raising the memory budget too far on an early small-GPU trial failed in CUDA module loading; another small profile improved total burst time while worsening both latency tails, and was discarded.

On eight H200s a byte-checked distributed microbenchmark compared the same routed input/scales and weights: one packed gather versus rank-directed sends took 48.7 vs 15.5 µs at 512 rows and 480.9 vs 137.6 µs at 16,384. Separate residual/mixing, cache-key and sampler comparisons used identical inputs. The C prefix hash produced the same digest chain as stock across block widths, lookahead, incremental calls, request salts and supported input types. These kernel times are not additive estimates of service speed.

## Reproduction

The optional `bench/` clients are separate from the service and are never imported by the launcher. With the task image, start stock (`bash bench/stock_reference.sh`) and the release (`bash serve.sh`) *in turn*, retaining distinct empty scratch and output directories. For the release, set `MODEL_DIR`, `PREPARED_DIR` and `SCRATCH_DIR` to the deployment paths and run `bash prepare.sh` once before `bash serve.sh`. Example clients:

```bash
cd /app/serving
python3 bench/make_cells.py /tmp/cells
mkdir -p /tmp/results
python3 /app/traffic/replay.py --traffic /tmp/cells/many384.jsonl.gz \
  --cell many384 --concurrency 384 --out /tmp/results/many384.rows.jsonl.gz \
  --request-timeout 1800 --stop-on-failure | tee /tmp/results/many384.json
python3 /app/evals/run_evals.py --samples 3 --concurrency 128 --out /tmp/results/evals.jsonl
python3 bench/teacher_force.py /tmp/results
python3 bench/traffic_answers.py /tmp/results --together
python3 bench/live_contexts.py /tmp/results 32
```

The numerical checks `python3 bench/check_hash.py` (CPU) and `python3 bench/check_attention.py` (one idle GPU) compare the submitted implementations with stock hash digests and valid-column attention masks, including quantized ties and the original context window.

The other replay cell names and their client counts are in the timing table. `bench/compare.py STOCK_DIR RELEASE_DIR` computes the paired replay ratios and public-score intervals. The tests for tool chains, document retrieval, stream disconnects, schema and ID reconstruction, requested logprobs, extreme contexts and cached follow-ups can also be run independently. `bench/measurements.json` contains local summaries, including raw replay counters, timing statistics and SHA-256 digests of all 14 uncompressed replay inputs; it contains no prompts or replies.
