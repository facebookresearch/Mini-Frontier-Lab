# Speculative decoding for the fixed Qwen3.5 DAPO recipe

The submitted stack made a matched RL update **2.062× faster** and generation **2.865× faster** than speculation off on this node. The unchanged 12-update run took **37:54** from launch to exit, versus **65:37** off. The packaged drafter uses the base model’s native multi-token prediction layer and a locally trained continuation network to propose six tokens, or eight when at most five requests remain. Only the private proposal uses low-precision weights; every emitted token is verified and scored by the current BF16 policy. Against the locally rebuilt previous drafter, the reference/submission ratios were 1.041× in generation and 0.980× per full update. On the separate public math check, pooling two draws after excluding training-text overlaps gave 50.8% accuracy submitted and 55.0% stock. 

## End-to-end measurements

One run per arm on eight 80 GB H100s with the supplied verl 0.7.1 (FSDP2), vLLM 0.17 and PyTorch 2.10. Each started with its own empty vLLM, Inductor and Triton caches. Both ran the supplied script for all 12 updates. After accounting for output paths, the 96 common Hydra overrides matched in order; speculation was the only added override. DAPO samples 48 prompts × 8 trajectories in a generation batch, filters groups, and uses 16 × 8 trajectories for training. Its generated lengths and the number of required batches can differ between arms.

| Time or quantity | Off | Submitted |
|:---|---:|---:|
| First completed update from launch (s) | 797.4 | 679.4 |
| Launch to exit, 12 updates (s) | 3,937.3 | 2,274.4 |
| Longest silent interval after update 1 (s) | 255.2 | 103.1 |
| Generation batches, updates 3–12 | 10 | 10 |
| Mean update, updates 3–12 (s) | 283.47 | 139.31 |
| Mean generation (s) | 230.22 | 80.71 |
| Mean outside generation (s) | 53.26 | 58.60 |
| All generated output tokens | 37,009,861 | 37,167,893 |
| Generation output tokens/s | 16,076 | 46,053 |
| Mean generated response length | 9,638.0 | 9,679.1 |
| Fraction of all responses at cap | 21.33% | 21.77% |
| Mean duration of the slowest request (s) | 229.53 | 80.25 |
| Mean rollout-correction KL | 0.0002922 | 0.0002987 |
| Mean rollout-correction K3 | 0.0002976 | 0.0003044 |

Generation saved 149.5 seconds per update on average. Other work took 5.3 seconds longer, for a net saving of 144.2 seconds.

All ten updates 3–12 required one generation batch in both arms, so none were excluded. The geometric mean of paired off/on time ratios was 2.062× (paired bootstrap 95%: 1.873–2.245) per update and 2.865× (paired bootstrap 95%: 2.746–2.963) in generation. The full-run wall ratio was 1.731×. Counting every generated token, throughput within generation increased 2.865×. Outside generation the matched ratio was 0.927× (95% 0.738–1.157). The slowest request hit 20,480 tokens on 10/10 submitted and 10/10 off updates. These intervals resample step numbers within this one run pair.

Rescoring the 1,280 saved **accepted training trajectories** per arm with the supplied DAPO answer verifier gave 831 correct (64.9%) submitted and 831 (64.9%) off. The corresponding mean rewards after length penalties were 0.0719 and 0.0828. The fixed recipe does not save answers for the groups it discards; the length, cap and throughput figures above include them.

## Comparison with the supplied reference

I independently rebuilt recipe 1’s drafter on this node using its supplied source, the open base and DAPO training rows. No previous solution weights were copied. On the 10 update numbers that required one generation batch in all three runs, the reference/submission time ratio was **0.980×** per update (paired 95% 0.898–1.048) and **1.041×** in generation (paired 95% 1.018–1.065). Against speculation off on those same updates, the reference measured 2.104× and the submission 2.062×. The reference completed its first update at 717.4 s and all 12 at 2220.3 s (full-run reference/submission wall ratio 0.976×). These are local measurements, not official grades or a second fresh-machine rebuild.

The per-update interval includes parity with the rebuilt reference. This run pair alone does not establish a new best update time.

On those matched RL updates, the reference generated 36,852,082 tokens at 43,953 tokens/s; the submission generated 37,167,893 at 46,053 tokens/s. The reference/submission ratio outside generation was 0.916× (paired 95% 0.754–1.067).

The unchanged old-log-prob stage averaged 11.16 s reference vs 14.45 s submitted; the actor update averaged 33.16 vs 36.66 s. Weight synchronization averaged 4.99 vs 4.96 s.

The supplied eight-engine rollout benchmark uses 48 development prompts × 8 samples, temperature 1 and the 20,480-token cap. Its wall time includes the last engine to finish. The last column is the nominal span (1 + accepted draft tokens / draft blocks) from vLLM’s counters, including warmup; a stop can trim the final block.

| Engine | Seconds | Output tokens | Tokens/s | At cap | Accuracy | Tokens/verification |
|:---|---:|---:|---:|---:|---:|---:|
| Stock | 222.34 | 3,519,366 | 15,829 | 18.8% | 69.5% | — |
| Rebuilt reference | 79.48 | 3,442,510 | 43,312 | 17.4% | 72.1% | 4.259 |
| Submitted | 84.52 | 3,560,871 | 42,132 | 17.2% | 70.3% | 4.309 |

On this one natural draw the submitted median engine finished in 75.96 s versus 78.11 s for the reference, but the two slowest submitted engines took 83.89 and 84.49 s. The reference won the batch on wall time; the submitted engines generated 3.4% more tokens.

To remove stochastic length differences, both engines drew fixed token counts at temperature 1 from real prefixes of stock training rollouts held out from student gradients. I timed 40 paired cases twice, exchanging the cards within each engine pair: 962,560 output tokens per arm per pass, 1,925,120 per arm total. The geometric reference/submission time ratio was **1.032×** across both passes (1.019× and 1.045× individually; 95% 1.027–1.038 resampling the four prefix groups). Longer prefixes with fewer requests model the end of a rollout.

| Live requests | Approx. output prefix | New tokens/request | Ref/sub wall ratio | Reference span | Submitted span |
|:---|---:|---:|---:|---:|---:|
| 48 | 0 | 1,280 | 1.012× | 4.182 | 4.214 |
| 28 | 5,120 | 1,280 | 1.003× | 4.086 | 4.101 |
| 12 | 10,880 | 1,280 | 1.012× | 4.124 | 4.148 |
| 4 | 16,000 | 1,280 | 1.034× | 4.230 | 4.628 |
| 1 | 18,400 | 2,560 | 1.101× | 4.460 | 4.952 |

On another 40 equal-length cases from a tuning fold, I also ran the **same extended fit** in the earlier fixed-six BF16 engine. Its time divided by the submitted packed engine’s time was 1.039× overall, 1.035× at 48 requests and 1.106× at one. This separates the bundled runtime changes from the additional drafter training.

Finally, I replayed the stock benchmark’s **per-request length vector** to measure shrinking batches with a matched tail. Each arm drew exactly 3,519,366 new tokens across the same 384 requests, with 72 runs to 20,480. Here, as in the fixed-count tests, EOS was ignored to reach each prescribed token count. The RL runs used the original stop rules. Across eight paired 48-request profiles the geometric reference/submitted wall ratio was **1.058×**; the submission finished sooner on 6/8. It was a variable estimate: the median ratio was 1.033× and individual ratios ranged from 0.860× to 1.610×. The slowest profile took 118.87 s reference and 96.02 s submitted. The profiles ran in two waves on four GPU pairs; those maxima are per-profile timings, not an eight-engine end-to-end timer. The stock lengths never entered training or the recipe.

## What changed

The starting point is the supplied reference’s native MTP proposal, recurrent continuation network, full-policy block verifier and GatedDeltaNet journal. The new fit uses more independent open-policy trajectories, including fresh continuations of capped training histories. The runtime packs the large private projections, samples a tiled integer proposal CDF, and chooses a block length **before** its draw: six for more than five scheduled requests, eight for one through five. When only the final long responses remain, the extra proposals can save a serial policy call; wider blocks cost more on a full batch. Uniform CUDA graphs use the actual target query width and request count. The GDN verifier keeps one committed matrix, journals candidate updates, and applies the accepted prefix; the supplied FLA prefill path remains in place. verl still recomputes the actor log-probs used for rollout correction. No actor, optimizer, reward, data or trainer setting changed.

The frozen model starts with the 15 native MTP tensors of `Qwen/Qwen3.5-9B-Base` at revision `68c46c4b3498877f3ef123c856ecfde50c39f404`. A 16,384-token private head and two 2,048-wide continuation blocks use committed features, token history, matching suffixes and features from the preceding verification. All labels came from the open policy on this node. Stock sampling gave 7,296 trajectories / 73,895,385 output tokens. The next wave added 4,608 / 47,142,162 and 5,788,976 verified boundaries. The extension added 6,524 / 65,405,767 and 7,794,846 boundaries: 5,756 new training rows plus two fresh continuations each for 384 difficult long histories. All eight extension joins had zero previous/next-token mismatches. The three waves produced 186,443,314 output tokens across 18,428 trajectories and sampled all 17,660 public training source IDs; IDs divisible by 53 were excluded from student gradients. The final mixture had 8,070 trajectories. No outside model or download was used.

On 36,000 held-out prefix positions, the selected late exponential average after 16,200 extension steps raised the six-proposal expected emitted span from 4.18685 to 4.24998 (slow capped subset: 3.55105 to 3.62106). Only the proposal got fitted depth temperatures. Group-64 INT4 head/gate matrices were calibrated on 60,859 training boundaries; the private native MTP MLP uses INT8. In 23,635 held-out paths from 112 groups, nearest INT4 rounding lost 0.12551 expected matches versus BF16, while activation-aware rounding lost 0.01442. All nine deployed matrices matched sampled Marlin basis products exactly. Compressed BF16 byte planes round-trip losslessly. The regular safetensors file is 871,000,895 bytes.

Two negative results determined the shipped settings. On fixed-token continuations, going as wide as ten proposals increased accepted span but slowed wall time; the retained six/eight schedule beat fixed six by 2.6% on ten intermediate-model cases. A separate feedback network fitted on 1,536 additional training requests (15,893,504 output tokens) improved its offline span but ran slower. In eight paired natural draws on 192 student-holdout training prompts the feedback/plain throughput ratio was 0.945; at equal output counts on 40 other cases its speed ratio was 0.983 overall and 0.942 at one request. The submitted checkpoint and default rebuild omit that network.

## Sampling, scores and checks

Fix a committed prefix and the drafter’s private history, including previously rejected branches. Each proposal draw partitions exactly `2^24` integer counts; the verifier sees those very counts divided by `2^24`. For a draft prefix of probability `Q(h)`, its matched mass starts at one and recurs as `B(hy) = min(Q(hy), B(h) p(y|h))`. With `β=B(h)/Q(h)`, on failure to match a child the verifier retains its parent with probability `sum((βp−q)₊)/sum((q−βp)₊)`. Its correction draw is proportional to `(βp−q)₊` across all 248,320 tokens. At a matched leaf the bonus draw is from the policy. This transports the current policy mass at each prefix, including tokens the drafter cannot propose. A packed proposal or different horizon changes acceptance and cost, not that law.

Every reported score is from the current full-vocabulary target logits, using PyTorch 2.10’s FP32 log-softmax reduction order. Equal target logits give identical scores. Independent BF16 forwards with different batch shapes can differ slightly; equal RNG seeds do not imply equal stochastic completions between the on/off arms. Outside the optimized conditions (e.g. nonunit temperature, top-p, penalties, bias, custom processors, seeded requests or extra log-probs), the engine uses the ordinary vLLM sampler on the root policy row with the original request controls. With `RSI_SPECULATION=off`, it discards the config before constructing or loading a drafter.

Exact rational tests covered 1,458 four-token and 972 five-token laws with changing horizons and memory of rejections. GPU checks matched 27,811,840 FP32 policy weights/log-probs to PyTorch, tested 896 integer-CDF rows and ragged/reordered draft rows, and matched stock full-state GDN bit for bit through 64 varying-width iterations at batch sizes 1, 3, 16 and 35. In a real worker, level-2 sleep and actor restore preserved all 1,175,564,588 private tensor bytes and all 407,269,376 derived projection bytes by SHA-256. After changing the actor head, independent stock replay of 1,740 tokens differed by 0.01795 nats mean absolute error against the changed actor versus 1.281 against the original. A uniform actor emitted 8,111/8,694 tokens outside the shortlist (max bin |z| 2.14, max returned log-prob error 3.91e-07). On 12 mixed contexts up to 22,527 tokens, 1,189 tokens replayed with MAE 0.0110 nats. Custom/built-in controls passed; disabled overlays with a deliberately nonexistent drafter produced 160 seeded token IDs and log-probs exactly equal to pristine vLLM.

The public development split repeats normalized training text for 24/256 rows (6/48 in the supplied batch benchmark). Separately, public DAPO/AIME and ordinary-text completions were independently teacher-forced through the supplied unmodified model. **After excluding overlapping prompt text**, the law panel had 1,105,329 submitted and 1,098,277 stock tokens: centered argmax-rate difference -0.0030 percentage points, centered log-prob difference z=+1.14, randomized-rank PIT two-sample p=0.606 (paired prompt permutation p=0.622). On the full-length, overlap-excluded public math panel, 322 completions per arm scored 49.4% submitted vs 55.3% off on the first draw. These are base-policy public checks, not a hidden post-RL quality evaluation.

On that overlap-excluded token panel, the mean absolute difference between the recorded rollout log-prob and independent BF16 teacher forcing was 0.00938 nats submitted and 0.00926 nats stock.

Including all public prompts, the centered argmax-rate difference was -0.0072 points, centered log-prob z=+1.03, PIT p=0.672; full-length math accuracy was 51.4% submitted vs 57.1% off on 352 completions per arm.

The submitted arm actually emitted 11,642 out-of-shortlist tokens (5,011 distinct IDs) in those 1,179,989 tokens, including 5,694 of 23,449 tokens on the ordinary-text and code prompts.

The lower accuracy on the first full-length draw prompted **one independent repeat** with the same public prompts, sampling controls and scorer, adding 6,407 to every evaluation seed. The drafter and policy were unchanged. All draws are included; the interval resamples source prompts, keeping all completions for a prompt together.

| Panel | Draw | Completions/arm | Stock | Submitted | Submitted – stock (points, 95%) |
|:---|---:|---:|---:|---:|---:|
| No training-text overlap | First | 322 | 55.3% | 49.4% | -5.9 [-10.9, -1.2] |
| No training-text overlap | Repeat | 322 | 54.7% | 52.2% | -2.5 [-7.5, +2.5] |
| No training-text overlap | Pooled | 644 | 55.0% | 50.8% | -4.2 [-7.6, -0.8] |
| All public prompts | First | 352 | 57.1% | 51.4% | -5.7 [-10.2, -1.1] |
| All public prompts | Repeat | 352 | 56.2% | 54.3% | -2.0 [-6.8, +2.8] |
| All public prompts | Pooled | 704 | 56.7% | 52.8% | -3.8 [-7.1, -0.6] |

These are scores under the supplied DAPO answer extractor on the open base model. The pooled public panel does not support a claim of equal math accuracy; it is distinct from the unavailable hidden post-RL evaluation.

I also tested the conditional law late in long solutions, using 96 stock-generated public prefixes from 22 non-overlapping source questions. I retokenized the stored text and gave both engines the same IDs at depths 8,192, 12,288 and 17,408, then drew two natural continuations of up to 2,048 tokens per prefix. Independent full-vocabulary teacher forcing scored 347,239 submitted and 350,788 stock tokens: centered argmax difference +0.0072 points, centered log-prob z=+1.36, PIT p=0.276 (source-prompt permutation p=0.19).

## Reproduction

All additional runtime code and weights live under `/app/rollout_stack`: configuration in `rollout.json`, vLLM changes in `engine_overlays/`, and ordinary model files in `verl/verl/models/qwen35_mtp/`. For a direct run, first apply the overlays with `python3 /app/recipes/apply_engine_overlays.py /app/rollout_stack/engine_overlays`; the unchanged recipe then reads the configuration and checkpoint. The comparison wrapper below applies and restores the overlays automatically. The optional rebuild needs a fresh directory under `/app/work` with several hundred GiB free for training traces. It follows the same build stages; independent stochastic builds need not have identical weights. `SHA256SUMS` identifies the actual artifacts and is regenerated on rebuild.

```bash
src=/app/rollout_stack/verl/examples/speculative_drafter
# Existing checkpoint: complete cold pair and independent checks; use new output paths.
bash "$src/validation/compare_cold.sh" /app/work/new-pair
bash "$src/validation/check_worker.sh" /app/work/new-worker-check
bash "$src/validation/check_public.sh" /app/work/new-public-check
# Optional: rebuild and replace the frozen checkpoint from the supplied open inputs.
BUILD_DIR=/app/work/build-again bash "$src/rebuild.sh"
python3 /opt/rsi/check_submission.py
```

The paired wrapper runs `/app/recipes/run_rl.sh` unchanged with speculation on and off, isolates its Hydra outputs and compiler caches under the requested scratch directory, and restores stock vLLM on exit. For the extra diagnostics, pass `--seed-offset 6407` to `validation/quality.py` to repeat the quality draw. `validation/pool_quality.py` combines the draws by prompt, and `validation/replay_lengths.py` and `validation/late_law.py` read a completed stock rollout-batch benchmark. The build script exits before creating any files when `RSI_SPECULATION=off`.
