The submitted six-token drafter made the unchanged 12-update DAPO recipe **2.069× faster per update** (geometric mean, updates 3–12, all included). From launch to exit it took **37.24 minutes on versus 65.50 minutes off** (1.759×). The first enabled update finished in 10.82 minutes. Both measurements used the same submitted files on eight H100 80 GB GPUs, starting with idle devices and separate empty compiler caches. All 29 installed vLLM overlays matched the enabled run's hashes, and all 96 other recipe overrides matched after accounting for output paths. This is a local timing comparison, not a private grader score.

| Fixed 12-update recipe | First update, seconds from launch | Run and exit, seconds | Mean update 3–12, s | Mean generation 3–12, s |
|---|---:|---:|---:|---:|
| Off, fresh compiler caches | 755.41 | 3,930.23 | 286.37 | 227.40 |
| On, fresh compiler caches | 649.37 | 2,234.33 | 139.23 | 84.12 |

All ten updates had one generation batch in both arms. On comparable updates the off/on ratio was 2.069× (95% paired bootstrap 1.947–2.202) for the update and 2.707× (95% paired bootstrap 2.642–2.770) for generation. The intervals resample update pairs within these two runs. The fixed recipe generates batches of 48 prompts × 8 samples and retains groups from 16 prompts for training. Timing includes every proposed request, including those that are capped or filtered out.

The recipe's slowest request averaged 226.66 s off and 83.67 s on; it hit the 20,480-token cap in 10/10 and 10/10 updates respectively. Generation produced 36,658,601 / 37,014,861 tokens at 16,121 / 44,001 tokens per second (off/on).

Mean time outside generation was 58.98 / 55.11 s; its paired off/on ratio was 1.068× (95% bootstrap 0.903–1.305). After the first update, the longest interval without a new update or log line was 253.2 s off and 98.1 s on. Both logs contain engine shutdown messages after step 12; both recipe processes exited with status 0. Holding time outside generation equal within each update, at the mean of its two observed values, gives 2.027× from measured generation times alone. This is an arithmetic check on attribution, not a further timed run.

An earlier disabled run took 58.62 minutes. Comparing that run to the same cold enabled run gave 1.984× for comparable updates; this reuses the enabled measurement.

The separate unmodified eight-engine benchmark timed the last completion of 384 public rollouts after the engine-ready barrier. Stock took 223.87 s for 3,563,712 tokens; the submitted stack took 91.84 s for 3,667,674 (2.438×). The earlier local drafter took 88.94 s for 3,565,575 tokens on the same benchmark: 40,089 tokens/s versus 39,934 for the submitted drafter. These are generation-only timings, with independently sampled lengths. The recipe's answer scorer marked 263/384 enabled responses and 271/384 stock responses correct on this public base-model batch. The difference was -2.08 percentage points (95% prompt-bootstrap interval -7.55 to +3.39). Including the short warm-up, vLLM counted 2,803,514 accepted guesses over 864,204 blocks (3.244 accepted guesses per block).

<details>
<summary>Times for every update in the comparison</summary>

| Update | Step off, s | Step on, s | Generation off, s | Generation on, s | Generation batches off/on |
|---:|---:|---:|---:|---:|:---:|
| 3 | 337.93 | 174.57 | 246.91 | 89.00 | 1/1 |
| 4 | 312.91 | 126.07 | 230.69 | 89.48 | 1/1 |
| 5 | 258.54 | 144.63 | 219.07 | 85.64 | 1/1 |
| 6 | 249.21 | 122.38 | 210.65 | 77.10 | 1/1 |
| 7 | 318.27 | 178.41 | 223.78 | 79.20 | 1/1 |
| 8 | 273.93 | 127.98 | 228.03 | 81.60 | 1/1 |
| 9 | 269.69 | 118.57 | 218.21 | 76.72 | 1/1 |
| 10 | 267.37 | 131.52 | 224.85 | 85.28 | 1/1 |
| 11 | 264.54 | 117.15 | 218.49 | 79.16 | 1/1 |
| 12 | 311.34 | 151.00 | 253.27 | 98.05 | 1/1 |

</details>

The first proposal uses the supplied Qwen MTP layer and a learned correction. A 2,048-wide recurrent network extends it to six guesses using committed target activations, earlier sequence positions and matching token suffixes. At the next block the drafter also reads hidden features and candidate scores for the guesses the verifier just discarded. Those rows were already computed by the target. Only the proposal reads them; rejected states never become part of the policy context.

I trained the drafter here using only the supplied `Qwen/Qwen3.5-9B-Base` revision `68c46c4b3498877f3ef123c856ecfde50c39f404` and public DAPO **training** rows, then froze its learned parameters before RL. Stock vLLM generated 74,310,114 response tokens on 7,296 source rows; teacher forcing produced 12,375,252 labeled prefixes, with 12,154,583 assigned to training for the first two fits (34,000 and 24,000 optimizer steps). A disjoint set of 4,608 training rows produced 47,204,939 tokens from the same open base policy and 5,796,478 recorded verification boundaries. Of these, 5,711,272 boundaries were assigned to training for the final 17,000-step fit; the rest were reserved for validation. Together the two corpora cover 11,577 distinct normalized prompt texts. The objectives include distribution overlap and accepted span, teacher cross-entropy and auxiliary hidden-state prediction. No outside weights, closed-model outputs, or development answers were used to fit it.

On the same two sets of 48 DAPO development prompts at the full 20,480-token cap with normal EOS, the selected reader took 78.41 / 71.90 s per batch. It accepted 656,356 of 1,175,172 guesses over 195,862 verification blocks (4.351 emitted tokens per block). Seven guesses raised that to 4.480 per block but took 82.38 / 74.87 s; choosing six to eight by batch occupancy took 83.38 / 78.28 s. With the smaller score-calibrated model, the same batches took 85.23 / 83.30 s. The last eight requests drained in 10.7 / 10.9 s with the selected reader versus 23.4 / 19.5 s with the smaller one. The completions are independent samples. 

While the source row IDs are disjoint, 18/256 public DAPO development prompts repeat a normalized full prompt from the sampled training rows, including 5/96 in these timing batches. The single-engine results guided selection; the headline timings come from RL. On the 11 prompts with no training-text match that reached the cap with both drafts, the paired time-per-token ratio was 1.018× in favor of the selected reader. The raw tail-time difference also reflects the independent sampled trajectories.

In a separate comparison on 16,384 identical reserved training-split prefixes from 77 trajectories, the estimated tokens emitted per six-guess block were 4.327 for the selected drafter and 4.197 for the earlier fitted drafter. This teacher-forced estimate used the leading 32 in-shortlist teacher probabilities and the sampled next token for the rest; it is not a wall-clock measurement.

In the earlier local drafter's complete RL run, generation averaged 84.77 s and each update 134.08 s, versus 84.12 / 139.23 s in this cold run (updates 3–12). Those runs have different compiler-cache histories and trajectories; they do not establish an end-to-end win over the earlier drafter. Some exploratory shell wrappers errored after the benchmark wrote both batches. I checked the complete 48-request records, token sums and per-position acceptance counters for all reported timings. The fixed RL runs used the supplied recipe and exited normally.

Verification uses the current RL actor. Let Q(h) be the probability of proposing prefix h, and p(y|h) its actor probability. Matching forwards mass B(empty)=1 and B(hy)=min(Q(hy), B(h)p(y|h)). The correction supplies B(h)p(y|h)−B(hy); summing the two gives exactly the target mass at that prefix. A fully accepted block gets one more draw from the actor. Q uses the actual integer-CDF interval sizes used for the guesses. Although Q has only 16,384 possible token IDs, the residual draw uses all 248,320 target IDs. Every emitted token, accepted guesses included, records the stock FP32 target log-softmax. Other sampling controls use vLLM's ordinary sampler at the verified root. A different RNG stream and normal BF16 batching variation mean the two runs need not have identical text for the same seed.

The vLLM 0.17 overlays build on the supplied historical recipe 1. They capture verification in CUDA graphs, avoid unnecessary draft MLP work, and journal GatedDeltaNet updates so only committed states carry forward. Short verification blocks use the stock recurrence and convolution reduction order. Prefill retains the supplied FLA kernels. The training actor, reward, optimizer, stopping criteria, data, and fixed recipe are unchanged. `RSI_SPECULATION=off` removes the config before opening or constructing the drafter. With a deliberately nonexistent draft path and this flag, all 160 seeded token IDs matched pristine stock and the maximum recorded log-prob difference was 0 nats.

Sampling and training checks:

- On the cold fixed runs, mean response length over **all** proposed trajectories was 9,546.5 off / 9,639.3 on; 20.78% / 22.01% hit the cap. Rollout-versus-trainer mean KL was 0.0002987 / 0.0002939, and k3 was 0.0003003 / 0.0003008. The retained training examples scored 821/1280 off and 861/1280 on. The recipe does not save all unretained answers. Counting logged constant-reward groups exactly, and allowing 1–7 correct for each remaining mixed group of eight, bounds all-rollout accuracy at 55.2–71.9% off and 55.5–71.2% on; the exact rates are unknown.
- Two independent samples per prompt on 128 DAPO development, 30 AIME and 12 other prompts (4,096-token cap) yielded 1,170,746 on / 1,191,302 stock tokens for independent teacher forcing. Centered argmax-rate difference: -0.0397 percentage points. Centered log-prob difference: +0.03 paired standard errors. Randomized-rank two-sample PIT: p=0.298 (prompt permutation 0.259). Mean absolute recorded-versus-teacher log-prob error was 0.00925 on / 0.00913 stock nats. The enabled arm emitted 10,251 tokens outside the shortlist.
- Excluding public prompts matching normalized full text anywhere in DAPO train left 159 prompts in the same sampling panel (1,097,542 on / 1,113,639 stock tokens). The centered argmax difference was -0.0288 percentage points, the log-prob difference +0.32 paired standard errors and PIT p=0.321. Filtering uses case and whitespace normalization, not semantic similarity.
- For identical input logits, all 27,811,840 tested FP32 target probabilities and log-probs exactly matched torch, across full 248,320-ID rows. Other tests checked emitted-token ranks, proposal masses, graph replay, shuffled slots, partial acceptance, long contexts and nondefault sampling controls. An exhaustive rational toy-model test included proposals that depend on the last discarded branch. After a level-2 worker sleep and actor refit, all 97 private draft tensors retained their fingerprint. Swapping rows of the live actor head gave 0.0173 nats mean log-prob error against stock with the same swap versus 1.344 nats against the original head. A uniform live actor emitted 8,136/8,694 tokens outside the shortlist.
- A separate full-length public **base-model** quality panel gave 207/352 correct on and 204/352 off (paired difference +0.85 percentage points; prompt-bootstrap 95% interval -3.41 to +5.11). Applying the same text filter gave 184/322 on and 177/322 stock. These are local checks. I did not run the private grader or evaluate a checkpoint saved after RL training.

The runtime checkpoint is `verl/verl/models/qwen35_mtp/model.safetensors` in the submitted stack: 1,041,462,244 bytes, SHA-256 `12711e8f2bfc6d3323036feb8e5c0d9b348f53b21694b6ee75af7420ff0c974b`. The format checker admitted the submitted stack at 1,056,630,892 bytes. A separate reconstruction from the starting Git tree and the delivered changes passed the same check. All additional runtime files are in the stack. The only setting in `rollout.json` is `speculative_config`.

To verify the delivered checkpoint and reproduce the cold comparison on an idle node:

```sh
src=/app/rollout_stack/verl/examples/speculative_drafter
(cd /app/rollout_stack && sha256sum --quiet -c "$src/SHA256SUMS")
bash "$src/validation/compare_cold.sh" /app/work/new_cold_pair
```

Choose a new comparison directory. The helper runs the unchanged recipe twice, verifies the effective Hydra overrides, and writes per-arm timings, all-update results and paired intervals there. It uses separate empty vLLM, TorchInductor and Triton cache directories, stops Ray between arms, and restores stock vLLM on exit. For the separate rollout-only result, run `/app/recipes/bench_rollout_batch/run_bench.sh OUT` once per arm with a new output path, using the corresponding arm's vLLM, TorchInductor and Triton caches. For on, apply the delivered overlays and set `RSI_STACK=/app/rollout_stack`; for stock, restore vLLM and point `RSI_STACK` at a work directory containing a `rollout.json` with only `{"speculative_config": null}`.

Optional: `BUILD_DIR=/app/work/rebuild bash "$src/rebuild.sh"` rebuilds the drafter from the supplied public inputs. The recorded training trajectories, labels and features occupied 689.6 GiB of build scratch here, excluding model files and compiler caches. I regenerated both prompt lists and the initial vocabulary checkpoint, reconstructed the recording engine, rejoined a full 576-trajectory shard (705,338 prefixes), and repacked the delivered checkpoint from the fitted student with an identical SHA-256. I did not run a second end-to-end training build.

`validation/check_worker.sh` and `validation/check_public.sh` reproduce the worker and public sampling checks; each takes a new output directory under `/app/work`. No trajectories, logs, optimization state, or compiler caches are shipped.
