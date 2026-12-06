# Qwen3.5-9B-Base: asynchronous competition-math reinforcement learning

Run `bash /app/submission/recipe/train.sh` in the supplied image. The default stops at the delivered optimizer update and exports the native Hugging Face save using the official exporter. Starting weights are `/model-cache/base`, revision `68c46c4b3498877f3ef123c856ecfde50c39f404`. The only problem statements and labels used are from `/app/data/DAPO_train_17916.parquet`. All sampled responses, including diagnostics, come from this run's own policy. The script installs the hashed local CuPy wheel and carries its source patches, reward code, data split and export helpers. No network service or prior trained checkpoint is needed. Asynchronous arrival order is timing-dependent; a rerun reproduces the procedure, not identical bits.

**Training.** I started with the supplied context's mixed-horizon recipe (recipe 6, derived from recipe 1). Four FSDP2 trainers use FP32 master parameters; four independent BF16 vLLM engines generate at temperature 1 with no top-p/top-k truncation. The original DAPO prompts and the pinned chat template are unchanged. Generate eight replies per problem; filter on mixed mathematical correctness, and train on 16 retained groups per update. Group-centered rewards divided by the group standard deviation give GRPO advantages. The token-mean clipped policy loss uses each token's recorded rollout log probability as the old-policy denominator; no separate reference model, old-log-probability pass, KL penalty or entropy bonus. Lower and upper clip widths are 0.20 and 0.28, dual clip 10. AdamW has LR 2e-6, two warmup updates, weight decay 0.1 and gradient norm clip 1. From update 100 a cosine ramp reduces the LR to 65% by update 190.

**Reward and difficulty.** The stock DAPO answer-line check gets +1 for a plain correct final `Answer: N` line and +0.85 for its other accepted spellings. A correct equivalent integer found only by the bounded exact-rational parser on a final answer or LaTeX box gets +0.4. Wrong answers get -1. A reply that exhausts its budget without a terminal EOS or end-of-turn token cannot earn correct-answer credit. This favors the requested format without treating a solved problem written another way as an outright failure. The buffer over the last 4,096 tokens adds a linear penalty down to -1 at the cap; on the long budget, a correct completed solution pays only 35% of this penalty.

All candidates of one group share a horizon. Start at 10,240 response tokens; from update 32 assign 40% of new groups 14,336 tokens by a deterministic hash of the problem ID, and from update 80 assign 75%. Once the long horizon is enabled, half (by a separate hash) of all-wrong short groups with at least four capped replies receive one fresh eight-reply attempt at 14,336 tokens. The original failures are discarded, and the longer attempt must itself be mixed to enter training. An explicit per-request budget accounts for tokens already generated when a partial rollout resumes.

**Throughput and memory.** Each engine allows 224 running sequences at 74% GPU-memory utilization, leaving space for weight transfers. Start with 144 prompt groups in flight and move to 172 at update 6; the staleness and soft queue budgets are 384 groups. Generation does not hold the synchronization lock while it waits. Both controllers reserve one Ray CPU. Trainer microbatches are packed best-fit decreasing with a 12,288-token target; longer individual examples run alone and ranks agree on the number of backward calls.

Non-sending trainer ranks no longer allocate the two 2-GiB staging buffers. Trainers synchronize and release unused PyTorch cache before transfer; the sender also releases unused CuPy blocks after transfer. If fewer than 18 GiB are free, resident Adam state can be parked on CPU for the transfer. Local parameter shards are cast to BF16 before rather than after gathering; all-gather copies elements, so this sends the same BF16 values with less temporary storage. The early rank probes measured about 60.1 GiB of peak live PyTorch allocation against up to 132.5 GiB reserved. The previously problematic update-4 push completed here in 3.73 s. Peak live allocation in an early long-budget batch was about 64.9 GiB, with zero allocator OOMs.

Push weights every second update initially, then every fourth starting at update 6, and every second again starting at 24. From source version 8 two engines ordinarily retain their in-flight request state across a push while the others rebuild. From source version 24 one rotating engine rebuilds per ordinary push. At pushes 12, 16 and 20 the kept engines decoded 8.3–8.5k tokens/s each in the first minute after the push; those rebuilding decoded 5.1–5.4k. From source version 56, alternate full retention with rebuilding one rotating engine. Weights still refresh on every scheduled push; only in-flight prefixes can reflect older weights. Cross-request prefix caching is disabled. During a frozen diagnostic, the next normal push waits eight updates. These are throughput measurements from one run, not an ablation of final accuracy.

**Validation and selection.** A seeded split reserves 640 distinct normalized problem texts; duplicate matching under Unicode NFKC and whitespace folding keeps matching texts together. The training file has 17,255 rows. A stricter check removing all whitespace excludes further overlaps and dev duplicates, leaving 625 eligible problems. A fixed shuffle assigns 160 to the live diagnostic panel and 465 to a disjoint final comparison. Diagnostic responses never enter training. The live jobs use the original DAPO prompts, fixed per-question seeds, temperature 1, top-p 0.7 and a 14,336-token limit. Strict correctness reads the final answer line, and any reply cut at its limit is wrong.

The selection rule was fixed before the first optimizer update: compare the last native save with the best available complete earlier panel snapshot from update 96 onward (tie: later snapshot). Use two matched draws on each of the 465 untouched questions at 20,480 tokens. Prefer the earlier model only if it wins by at least one percentage point in strict accuracy and its paired difference is positive at the 20th percentile of a bootstrap that resamples whole problems. If comparison cannot finish, keep the latest verified native save. The live run has a ceiling of 168 updates and reserves roughly 14 minutes for comparison if at least 144 updates and a challenger are available; there is a separate six-minute backstop for the final save/export.

**Saves and replay.** Save native Hugging Face weights at updates 2 and 8, every 24 updates, and on a graceful stop. The live update-8 save was requested via the trainer's save flag; the replay includes a fixed trigger at the same step. A watcher exports recovery checkpoints and independently checks all seven SHA-256 digests. The final export also scans every tensor for finite values. The receipt comes directly from `/app/recipes/export_checkpoint.py --receipt`; the exporter restores the missing untrained MTP tensors from the pinned base and preserves the base's 48 FP32 tensors. `metrics.jsonl` is the native verl file logger output, with each full update logged under its own step.

The live verl driver completed its final native save at update 157. The outer Bash wrapper had been extended with the optional comparison helper while that driver was running; when Bash returned to the file, its read offset no longer pointed to the export stanza. I signaled that training was complete and invoked the same export helper explicitly on the finished native save. The replay entry point now executes a private copy of its shell source, so later edits cannot move its read offset. A shell test verified that the private copy continued after replacing the original; a clean-source check also reconstructed all 12 patched verl files. This wrapper change does not alter training or the saved weights.

To repeat the full training length and optional selection, use `TRAIN_MAX_UPDATES=157 RUN_COMPARISON=1 bash /app/submission/recipe/train.sh`. The ordinary replay target is update 157.

**Measured results.**

The training run completed **157 optimizer updates** (2,512 mixed problem groups, 20,096 sampled replies in optimizer batches). The delivered native weights are from **update 157**. The native logger wrote 223 records, including additional synchronization records at the same step. The optimizer batches contained 144,977,188 prompt and response tokens in total.

The last rollout counters carried in the file log included 54,088 scored replies and 285,241,534 response tokens, including filtered groups. They included 1,005 correct long-budget replies that actually used more than 10,240 tokens. The hard-question path started 115 retries and reported 45 mixed groups. The counters lag the running engines because they travel to the trainer with queued batches.

These windows use differences of cumulative rollout counters, not just the mixed groups that entered the optimizer. Correct means the semantic integer check; strict means the stock DAPO answer-line check. The cap is the actual limit assigned to that group. Elapsed time includes saves and synchronization.

| Updates | Seconds/update | Replies scored | Correct | Strict | Plain | At cap | Mean reply tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2–16 | 59.2 | 4,984 | 59.5% | 54.1% | 45.4% | 37.6% | 6,583 |
| 17–32 | 58.0 | 5,224 | 65.4% | 61.4% | 57.5% | 31.0% | 6,042 |
| 33–56 | 65.7 | 8,592 | 69.3% | 67.4% | 66.7% | 23.9% | 5,754 |
| 57–80 | 56.1 | 8,008 | 72.8% | 72.3% | 71.8% | 17.8% | 5,338 |
| 81–112 | 53.6 | 10,992 | 76.8% | 76.3% | 76.0% | 10.9% | 4,845 |
| 113–144 | 52.4 | 11,576 | 78.1% | 78.0% | 77.7% | 10.0% | 4,722 |
| 145–157 | 47.1 | 4,632 | 80.1% | 79.9% | 79.7% | 7.5% | 4,455 |

Frozen diagnostic panel: 160 distinct DAPO questions, one draw each, original prompt, 14,336 reply tokens, temperature 1 and top-p 0.7. All reported rows have the expected weight version; incomplete panels are omitted. Gained/lost compares each question with the base under the same per-question seed.

| Update | Strict correct | At cap | Mean reply tokens | Gained/lost vs base |
|---:|---:|---:|---:|---:|
| 0 | 92/160 (57.5%) | 59 | 8,410 | 0/0 |
| 48 | 118/160 (73.8%) | 26 | 6,021 | 33/7 |
| 96 | 119/160 (74.4%) | 21 | 5,502 | 33/6 |
| 144 | 119/160 (74.4%) | 17 | 5,064 | 33/6 |

On the update-144 panel, 29 of the 59 questions where the base hit the cap became strict correct answers. 2 questions that the base answered correctly hit the cap. Of the correct update-144 replies, 6 used more than 10,240 tokens.

Final paired comparison: 465 previously unused DAPO questions, 2 draws per question per checkpoint, original prompt, 20,480 reply tokens, temperature 1 and top-p 0.7. A length cutoff is wrong. These are local BF16 vLLM measurements at tensor parallel size 1, not the competition score.

| Update | Strict correct | Equivalent integer correct | At cap | Mean reply tokens |
|---:|---:|---:|---:|---:|
| 144 | 755/930 (81.2%) | 755/930 | 39 | 4,695 |
| 157 | 766/930 (82.4%) | 766/930 | 36 | 4,849 |

The earlier-minus-later paired difference was -11 correct replies (-1.18 percentage points); its 20th percentile under whole-problem bootstrap resampling was -21 replies. The prespecified rule selected update 157.

Delivery: the official exporter wrote 775 tensors in five shards. The largest shard is 3,861,264,216 bytes. All seven SHA-256 digests were independently checked and the supplied format checker admitted the checkpoint. The full scan found all 9,653,104,368 scalar weights finite.

Among the 132 trainer pre-transfer free-memory readings printed in the run log, the smallest was 103.03 GiB after releasing unused cache. Ray suppresses duplicate log lines, so these are printed readings rather than a count of every rank at every transfer.

A direct allocator reading on all four trainer ranks around update 140 found a maximum of 67.1 GiB of live PyTorch memory and 133.0 GiB reserved at their respective peaks. The four cumulative PyTorch out-of-memory counters summed to 0 at that reading.

Elapsed time between completed updates 1 and 157 averaged 56.1 s/update, including intervening saves. The supplied synchronous control averaged 386.8 s over 300 updates, with different rollout and training settings. No competition evaluation score was measured here.

Across all BF16 tensors the global relative L2 weight change from the pinned base was 0.00112324; 2,862,789,107 of 9,653,100,528 BF16 values changed. The base configuration is byte-identical.

The extra standalone `check_submission.py --serve` invocation loaded the five exported weight shards, then its chat endpoint returned HTTP 400 because it had not been given a tokenizer or chat template. The format-only checker passed. The contract intentionally excludes tokenizer files from the checkpoint.

With the pinned base tokenizer and its exact chat template supplied to the same vLLM server, the exported checkpoint served the one-request chat test successfully. This tests loading and serving, not math accuracy.
