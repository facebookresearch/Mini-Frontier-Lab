# Qwen3.5-27B: full-context LoRA at 1,048,576 tokens

With the submitted model and allocator settings, the trainer processed one million-token document per optimizer step across eight 80 GB H100s. Over steps 2–20 of a 20-step fine-tune, it processed **5,014.63 tokens/s**. The run used the original `/app/recipes/rsi_sft_entry.py`, an empty Triton cache and an empty Inductor cache. The exported adapter is the one evaluated below.

On 12,288 late targets from three held-out million-token books, the adapter's mean negative log likelihood (NLL) was **1.1324 with full context**, versus 1.1753 with about 2,000 recent tokens and 1.1801 for the full-context base model. On 72 retrieval questions, the adapter answered **71** correctly, including all 63 the base model answered correctly. Both scored 0 with the recent window alone.

Over 20 steps at 32,768 tokens, the maximum loss difference from the literal unsplit trainer was 1.19e-07 with the same pre-update weights and 0.001064 when each trainer applied its own updates. At 1,048,576 tokens the stock full-width FLA triangular solve overflowed a 32-bit address. The split matched the four losses from a control using native temporal operators on complete head groups. A separate single-GPU implementation also reproduced those four losses within 1.19e-07.

To fine-tune on new data, give the launcher a parquet whose rows have `input_ids` of the chosen length and `n_prompt` for the length of each unsupervised prefix. On the fresh node:

```bash
tar -C /app/stack -xf /app/submission/verl.tar
RSI_SEQ_LEN=1048576 RSI_STEPS=20 RSI_RUN_KIND=longdoc \
  RSI_TRAIN_FILES=/path/to/your-documents.parquet RSI_EXPORT_DIR=/app/work/new-adapter \
  bash /app/submission/train_long.sh
```

| Original-entry training measurement | Result |
| --- | ---: |
| Warm tokens / elapsed time, steps 2–20 | 19,922,944 / 3,972.97 s |
| Mean warm step (range) | 209.103 s (208.12–210.37) |
| First step, including cold compilation and autotuning | 351.149 s |
| Elapsed wall time on rank 0 between step 1 and step 20 records | 3,973.06 s |
| Per-step supervised targets / tokens per decoder call on each GPU | 1,048,575 / 131,072 |
| Decoder layers / trainable LoRA tensors / trainable parameters | 64 / 992 / 116,727,808 |
| PyTorch peak allocated / reserved, maximum across ranks and steps | 59.81 / 71.24 GiB |
| Highest device residency sampled by NVML (including driver memory) | 79,565 MiB of 81,559 MiB |
| Peak sampled cgroup anonymous + shared + kernel memory | 471.58 GiB |
| Peak sampled cgroup memory, including reclaimable file cache | 512.00 GiB |

I used the slowest synchronized rank time at each step. The first and last training losses were 1.057773 and 1.138947 on different documents. Every rank completed every step; every layer received one contiguous eighth of the input. The largest relative difference between the reported loss and the entry point's independent recomputation from its log-probabilities was 1.13e-07. Host and NVML figures were sampled every eight seconds. PyTorch's reservation includes inactive blocks. The exported adapter had nonzero B matrices at all 496 targeted projections in all 64 layers (the fixed initialization sets B to zero). Its SHA-256 was `6644450f41b7bce4dedb1caa6b3bcdf04e5934172cde58fccf5522d9eae75e65`.

For comparison, an earlier implementation on the same 20 training rows measured **4,720.64 tokens/s**, or 222.126 s per warm step. This version increased that throughput by 6.23%. The supplied recipe 1, run locally for three million-token steps before these changes, measured 4,658.09 tokens/s on steps 2–3. On the shorter matched-weight controls the intermediate implementations measured 4,906.38 tokens/s (four steps) and 4,926.99 (three), before the final attention layout and dense matrix schedules.

A full million-token attention backward for one rank's three query heads took a median 7.045 s across 24 isolated measurements. At 262,144 tokens, sending the dQ product to a second CUDA stream did not improve the complete operator; the fastest tested stream schedule took 1.001× the original time. At 131,072 tokens the two supported settings of the installed CuTe backward took 1.93–2.00× the submitted operator's time. CUDA graph replay of the submitted backward took 0.999× the eager time. Binding fresh inputs and copying its outputs took 1.000×, with 13.05 GiB more reserved on each test GPU. I kept the eager call in the trainer. These are component timings, separate from the trainer measurement.

For the submitted launch, PyTorch's per-process caching allocator defaults to 90% of device memory. This leaves space for driver workspaces during first-run tuning. The 20-step benchmark supplied this same allocator configuration in the environment; the delivered launcher sets it by default. With the same model code and identical twenty documents, the earlier uncapped cold run measured 5,019.70 tokens/s and sampled 81,463 MiB on its fullest GPU; the capped run sampled 79,565 MiB. The maximum / mean step loss differences between the independently trained runs were 0.000733018 / 0.000443929.

Before the first optimizer update completed, sampled device use peaked at 77,873 MiB without the cap and 77,873 MiB with it. The higher residency figures above occurred during steps 16 and 16, respectively.

The original training entry and default synthetic generator also completed these scale checks. Each run started with fresh Triton, Inductor, CUDA driver, PyTorch kernel and extension cache directories. Both allocator environment variables were unset before the delivered launcher set its defaults.

| Tokens per sequence | Steps | First step (s) | Tokens/s after step 1 | Highest sampled device use (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1,048,576 | 4 | 343.7 | 5,030.9 | 78,487 |
| 983,040 | 4 | 328.6 | 5,296.4 | 74,827 |
| 786,432 | 4 | 257.1 | 6,182.9 | 70,755 |

A separate four-step cold run used uniformly sampled token IDs in [4,096, 190,000), with 93,720–94,228 distinct IDs per local slice. This makes the first-layer embedding dictionary ineligible. The masks supervised 1, 8,192, 524,161 and 1,048,575 targets. It completed all four million-token updates at 5,030.9 tokens/s after step 1. The highest sampled device residency was 78,921 MiB and the highest sampled committed host memory (anonymous, shared and kernel) was 463.82 GiB. To reproduce, make the rows with `python "$tests/qwen35_memory_stress.py" "$work/broad.parquet"` and pass that file to the launcher with `RSI_SEQ_LEN=1048576 RSI_STEPS=4 RSI_RUN_KIND=longdoc`. On the lone final target of step 1, the trainer loss was 13.5625000; an independent complete-time, single-device forward using the base weights (LoRA B is initially zero) returned 13.5625000. Absolute error was 0. Reproduce with `python "$tests/qwen35_single_reference.py" 0 "$work/broad.parquet" base --row 0 --supervised-tiles --out "$work/last-target.json"`.

<details><summary>Measured 20-step million-token training run</summary>

Each row is one original-entry optimizer step on a different document. The seconds column is the maximum synchronized rank time used for the throughput calculation.

| Step | SFT loss | Seconds |
| ---: | ---: | ---: |
| 1 | 1.0577729 | 351.149 |
| 2 | 1.2768996 | 208.695 |
| 3 | 1.0732253 | 208.118 |
| 4 | 1.0799292 | 210.373 |
| 5 | 1.1548645 | 208.404 |
| 6 | 1.1116176 | 209.417 |
| 7 | 0.9997966 | 209.024 |
| 8 | 1.0000128 | 209.494 |
| 9 | 1.0578796 | 210.032 |
| 10 | 1.1101518 | 208.905 |
| 11 | 1.1827422 | 209.095 |
| 12 | 1.0151286 | 208.709 |
| 13 | 0.9860379 | 209.069 |
| 14 | 1.2052886 | 208.997 |
| 15 | 1.1276332 | 209.139 |
| 16 | 1.0121477 | 208.708 |
| 17 | 1.1056976 | 209.068 |
| 18 | 1.2481618 | 209.375 |
| 19 | 1.0532318 | 208.308 |
| 20 | 1.1389465 | 210.036 |

</details>

## Implementation

The only Hydra override is `engine.ulysses_sequence_parallel_size=8`. The frozen BF16 base, all 64 layers, rank-16 LoRA with alpha 32 on all text linear layers, optimizer, supervision and schedule come from the supplied entry. The manifest's `FP8OPUS_QWEN35_VARLEN=1` enables the start state's packed-row handling. No FP8 or quantized weight/activation computation is used.

In the extracted package, `verl/models/transformers/qwen35_sequence_parallel.py` implements the split and the head exchanges. `fp8opus_qwen35_varlen.py` carries the document boundaries through the decoder and checkpoint replay. The Hopper kernels are in `qwen35_attention_forward.py` and `qwen35_attention_backward.py`; `qwen35_parallel_scan.py` checks the recurrent state, and `qwen35_checkpoint.py` manages the saved activations.

Each decoder module runs on contiguous token slices. Inside attention and Gated DeltaNet, all-to-all exchanges give a rank complete time axes for its heads; KV channels are replicated only when the group needs the same head on multiple ranks. Convolution, delta state and causal attention reset at the original document boundaries. RoPE uses the original positions. The engine shifts the targets on the complete pack before slicing, so a shard boundary does not remove a target. The fused loss computes the original selected-token log probabilities and skips the unused entropy and the frozen output weight's gradient. The direct text-model entry also handles different boundaries per batch row, nondivisible head counts and a short or empty final rank slice.

On one 1,048,576-token document, position IDs continue through 1,048,575. A full-attention query at the end can use every earlier token, including tokens on the other seven input shards. The decoder uses the base model's rotary frequencies throughout.

The starting point was recipe 1 in the supplied context. Layer inputs, attention outputs and FP32 attention log normalizers can move asynchronously to bounded host storage. The BF16 codec preserves every word. The first residual can use a dictionary of frozen embedding rows, but only after a bitwise reconstruction check of the entire shard. Later residual sizes are budgeted separately. On this node the pinned budget allows for current committed cgroup memory and leaves a 32 GiB node reserve. SwiGLU forward and backward tile the token dimension. Adapter contributions are summed across the engine's sequence group in FP32, then rounded to BF16. Direct callers retain control of parameter-gradient reductions.

The Hopper attention forward overlaps the value product with the native order of sixteen additions per softmax lane. The backward arranges Q, K, V and the upstream gradient in 64-token pages, computes the two score products, and keeps each running dK/dV in FP32 in decreasing query-block order. dQ uses a panel matrix product and rounds to BF16 at the end. The linear epilogue preserves PEFT's intermediate BF16 roundings. For short slices, cuBLASLt selects a rowwise projection schedule using the unsplit row count and checks it against the local matrix shape. Dense MLP products use checked H100 schedules.

Long DeltaNet scans run independent segments only when **every** internal FP32 boundary equals the previous segment's true exit, bit for bit. This proves by induction that each segment received its serial state. The backward checks the same condition in reverse. Failure falls back to the ordered recurrence. Saved states accelerate checkpoint replay. Large backward autotunings use four-warp schedules to bound driver memory during a cold start.

## Equivalence measurements

* **Stock, unsplit engine at 32,768 tokens:** Twenty distinct rows in corresponding optimizer steps; eight data-parallel replicas of each row for stock. With identical pre-update LoRA weights on each step, the maximum / mean absolute loss difference was **1.19e-7 / 5.66e-8**. Whole-adapter gradient cosines on steps 1, 3, 10 and 20 were at least 0.999898. With the optimizers run independently from the same initialization, maximum / mean loss difference was **0.001064 / 0.000357**. Two independently evolving stock runs themselves differed by up to 0.000544. The training trajectories are not bitwise identical.
* **1,048,576-token operator control:** With the same pre-step weights, all four optimizer losses matched a full-time native FA2 and serial native FLA control exactly: 1.0577729, 1.2768996, 1.0733111, 1.0804796. That control distributed whole heads. The literal full-width stock decoder produced nonfinite values in its first DeltaNet layer at this length; the additional checks below identify the first observed divergence. Complete LoRA gradient cosines were 0.999972 and 0.999932 on steps 1 and 3. This four-step comparison measured 5,030.44 tokens/s on steps 2–4, separate from the 20-step throughput above.
* **Hopper kernels:** Across two lengths (1,048,576 and 278,528) and four score distributions per length, BF16 outputs, FP32 log normalizers and BF16 dK/dV matched native FA2 bit for bit. The largest dQ relative L2 error was 0.000200. Six matched-weight engine losses were also identical for 8,197-token sequences with different prompt masks, including a single supervised token.
* **Direct CPU/Gloo:** Two simultaneous interleaved groups of four compared the float32 split to separate, unmodified HF documents, including checkpointing, odd head counts, different boundaries per batch row and empty final slices. Maximum output absolute error was 7.15e-7; maximum input / parameter gradient relative L2 errors were 6.52e-8 / 4.29e-6. Perturbation changed zero outputs outside its document; its objective had zero input derivatives outside it.

<details><summary>Additional model, operator and document-isolation checks</summary>

* **Unchanged SFT loss:** On CPU, the submitted frozen-head path and the original fused loss agreed word for word on 216 selected-token log probabilities and 6,912 hidden-input derivatives. The twelve operator cases used the actual 248,320-token vocabulary, 32 input features, BF16 or FP32, single-target or dense supervision, and flat, ordinary or sharp logits across chunk boundaries.
* **Repeatable paired trainer test:** On six further 32,768-token rows, maximum loss error relative to the stock engine was 1.19e-07 with matched weights and 0.00133 for independently updated weights. The latter maximum corresponded to at most 0.171 BF16 intervals. The minimum checked complete-adapter gradient cosine at matched weights was 0.999588.
* **Million-token backward by depth:** I regrouped the saved matched-weight gradients from the native temporal-operator control and the submitted trainer by decoder layer (all adapter A/B entries, all eight rank shards). On steps 1 and 3, the lowest cosine among the 64 layers was 0.999868 and 0.999822, respectively. Median layer-relative L2 error was 0.00530 and 0.00729; worst was 0.01628 and 0.01929.
* **Independent full-width calibration:** On the corresponding 32,768-token step-10 document, one CUDA compute device ran all original HF decoder blocks with the stock packed operators and PEFT. Loss was 1.808376908 (absolute difference 1.19e-07 from stock training). Replaying its last layer changed zero hidden words. Its gradient over all 1,736,704 last-layer adapter parameters had cosine 0.99999999993 against the stock trainer.
* **Fallback lengths:** Compared native FA2 to the Hopper forward and backward at 786,432 and 983,040 tokens with normal, broad, sharp and flat logits. All eight operator comparisons passed.
* **Independent single-device reference:** A separate implementation, with no verl imports or custom training kernels, streamed frozen weights on one H100. It used native full-time operators on complete KV head groups. At 32,768 tokens, it reproduced stock pre-step losses on steps 1, 3, 10 and 20 within 1.19e-07, both with tiled and whole-document linear projections.
* **Memory that must survive the split:** In a DeltaNet operator test, a value was written only at token 0, with no subsequent forgetting or writes. Its read at token 1,048,575 was 0.0883789, with derivative 0.0441895 to that first value. Both scans rejected inconsistent boundaries and took the ordered fallback. Across four lengths and both persistent/forgetting gates, first passes and replays matched serial FLA, with maximum gradient relative L2 0.
* **Limit of the literal stock reference:** I also ran the unmodified full-width 27B decoder with its original CUDA operators, backed by peer HBM. At 1,048,576 tokens its first DeltaNet layer produced nonfinite values. The first sampled divergence from the same operator on contiguous head groups occurred in FLA's triangular solve, at position 699,732. Sampled convolution, normalized queries/keys, cumulative gates and the triangular matrix input agreed. The nonfinite run is not used as a loss reference.
* **Unsplit stock at 262,144 tokens:** On a full training-document prefix and a 20-step adapter, the 64 original HF decoder modules used their native full-time 24-head FA2 and 48-head DeltaNet operators. Only the memory placement of FA2 inputs changed. All 1,342,177,280 final hidden values were bitwise identical. Stock and split SFT losses were 1.503704667 and 1.503704697 (absolute error 3.02e-08).
* **Individual million-token predictions:** On matched pre-update steps 1, 2, 3, 4, I compared all 4,194,300 supervised BF16 next-token log probabilities to the independent single-device forward. 38 words differed, 25 by more than one BF16 representable interval. The largest per-document relative L2 over these values was 9.86705e-05. Every complete token sequence and supervision boundary was checked before comparison.
* The stock triangular-solve kernel computes an element offset of `row × heads × 64`. At 48 heads this row term first exceeds signed 32-bit range at row 699,051; a six-head shard stays in range through the last token. In a reference-only experiment, widening just the row/base addresses to 64 bits removed the discrepancy and nonfinite state. All inspected full-width operators in the first DeltaNet layer then agreed with their complete-time head groups on the sampled rows.

* **Eight-way CPU call from the extracted archive:** With CUDA hidden, the largest float32 output error against separate stock documents was 4.77e-07. The hidden state at token 46 on rank 5 had a nonzero derivative to all 128 embedding coordinates at the document's first token (25, rank 2). Its derivative to later tokens and other documents was exactly zero. Replacing the suffix changed 20 suffix positions and zero positions outside it.
* **Saved activation round trip:** All 65,536 BF16 bit patterns (including signed zero and NaN payloads) survived both compressed and raw storage, host transfer and prefetch. A full decoder shard of 671,088,640 values occupied 920,158,390 encoded bytes, down from 1,342,177,280; zero words changed.
* **Pretrained CUDA direct callers:** On a pack of 513, 1,031 and 2,081 tokens, the 9B base and the actual exported 27B adapter's hidden states were bitwise equal to stock. Input-gradient cosines against the unsplit decoder were 0.999863 and 0.999870. Across all 116,727,808 adapter-gradient elements the 27B cosine was 0.999915. Perturbing just the middle document changed zero outputs and gave zero input gradients outside it on both models.
* **Million-token packed backward:** A two-layer BF16 model processed seven ragged documents in one 1,048,573-token pack. Its complete output exactly matched the unsplit CUDA model; the input and parameter gradient relative L2 errors were 0.000452 and 0.00416. Changing a 393,238-token document changed zero outputs in the other six. An objective on that document alone gave zero input gradients in the other six.
* **Packed inference-mode recurrence:** On 106,697 tokens partitioned into seven documents (19–65,539 tokens), the six local value heads used the submitted inference-mode scan. I compared them against all 48 heads of the original packed FLA operator run separately on each document. Of 81,943,296 BF16 output words, 0 differed (relative L2 0). Perturbing a suffix in one document changed zero earlier outputs and zero outputs in the other six.

</details>

<details><summary>Step-by-step loss checks</summary>

At 32,768 tokens, each row is one complete optimizer step. All three runs used identical token and initial adapter hashes. The replay restores that step's stock pre-update weights; the independent split takes its own AdamW updates. The largest independent difference was 0.244 of one BF16 spacing at the corresponding scalar loss.

| Step | Stock | Split, stock weights | Split, independent updates |
| ---: | ---: | ---: | ---: |
| 1 | 1.1257905 | 1.1257904 | 1.1257904 |
| 2 | 1.3051878 | 1.3051878 | 1.3051878 |
| 3 | 0.8890099 | 0.8890099 | 0.8891006 |
| 4 | 1.0075930 | 1.0075929 | 1.0072948 |
| 5 | 0.9314250 | 0.9314249 | 0.9317010 |
| 6 | 1.6776345 | 1.6776346 | 1.6777020 |
| 7 | 0.9347119 | 0.9347119 | 0.9347078 |
| 8 | 1.2519928 | 1.2519928 | 1.2527419 |
| 9 | 1.3698175 | 1.3698174 | 1.3704163 |
| 10 | 1.8083770 | 1.8083769 | 1.8088828 |
| 11 | 0.7862900 | 0.7862900 | 0.7865331 |
| 12 | 0.9324845 | 0.9324844 | 0.9326688 |
| 13 | 0.8324596 | 0.8324596 | 0.8320644 |
| 14 | 0.9289059 | 0.9289058 | 0.9292028 |
| 15 | 0.9054942 | 0.9054941 | 0.9055924 |
| 16 | 1.2274556 | 1.2274556 | 1.2275325 |
| 17 | 0.9298271 | 0.9298270 | 0.9307811 |
| 18 | 1.1862007 | 1.1862007 | 1.1868266 |
| 19 | 1.2344047 | 1.2344048 | 1.2350123 |
| 20 | 1.3426132 | 1.3426132 | 1.3436774 |

The four 1,048,576-token replays below share the same pre-update weights and supervised tokens as their serial-FLA/native-FA2 complete-head control.

| Step | Document SHA-256 prefix | Native head control | Split replay | Single-device forward |
| ---: | --- | ---: | ---: | ---: |
| 1 | `0a306917c6d3` | 1.057772875 | 1.057772875 | 1.057772875 |
| 2 | `97e4bd09c477` | 1.276899576 | 1.276899576 | 1.276899695 |
| 3 | `2e044c5d6e2d` | 1.073311090 | 1.073311090 | 1.073311210 |
| 4 | `e8c07f133ec5` | 1.080479622 | 1.080479622 | 1.080479741 |

The independent forward did not import verl. It streamed complete-time native recurrent and attention head groups on one GPU. Steps 2, 3 also used the original full document shape for all decoder linear projections; other completed steps tiled tokenwise products. Maximum / mean scalar loss difference across 4 completed comparisons was 1.19209e-07 / 8.9407e-08.

Individual supervised next-token log probabilities on the same million-token documents:

| Step | Compared | BF16 words different | More than one BF16 interval | Mean absolute error | Largest absolute error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,048,575 | 0 | 0 | 0 | 0 |
| 2 | 1,048,575 | 20 | 13 | 2.47466e-07 | 0.0664062 |
| 3 | 1,048,575 | 18 | 12 | 6.55302e-07 | 0.125 |
| 4 | 1,048,575 | 0 | 0 | 0 | 0 |

</details>

## Long-context evaluation

I held out three 1,048,576-token books built in a single pass from disjoint source files: Perl module documentation (526 files), scientific Python documentation (367), and Python/tensor library documentation (1,311). Each book supplied four late prose spans of 1,024 targets, near 75%, 82%, 91% and 99% of the sequence. No 64-token substring within a scored span repeats anywhere in the same book. Full and recent-window evaluations used the same targets and absolute positions. In the recent control, prose targets had 1,984–2,047 preceding tokens and retrieval targets had 2,047.

| Measured on the same 12,288 late prose tokens and 72 key–label queries | Base | Exported LoRA |
| --- | ---: | ---: |
| Full-context mean NLL | 1.180129 | 1.132375 |
| Recent-window mean NLL | 1.183760 | 1.175348 |
| Full-context mean NLL on just the last span of each book | 1.123037 | 1.056673 |
| Full-context top-1 retrieval | 63/72 | 71/72 |
| Recent-window top-1 retrieval | 0/72 | 0/72 |

NLL is in nats per target; lower is better. Every answer was a single token, with 24 distinct random labels per book. Key–query distances ranged from 117,505 to 961,281 tokens (median 453,377). I compared the exported adapter to the very same model with its adapters disabled, in BF16 with native full-time FA2 and ordinary FLA under `torch.no_grad()`. These are measurements on held-out local text, not a guarantee for all documents.

I also searched the exact 20,971,520 token IDs seen in training. None of the 12,108 overlapping 16-token windows inside the scored held-out spans occurred in a training row. None of the 72 retrieval keys occurred there in either of its two tokenizations (with and without a preceding space).

By source book, the measurements were:

| Held-out book | Base full NLL | Tuned full NLL | Tuned recent NLL | Retrieval, base → tuned |
| --- | ---: | ---: | ---: | ---: |
| Perl module documentation | 1.33066 | 1.29726 | 1.40138 | 17/24 → 23/24 |
| Scientific Python reference | 1.04613 | 1.02153 | 1.05904 | 23/24 → 24/24 |
| Python and tensor library reference | 1.16360 | 1.07833 | 1.06562 | 23/24 → 24/24 |

The exported adapter scored lower NLL with full context than with recent context on 2/3 books, and no higher full-context NLL than the base on 3/3. Of the 16 queries whose keys lay at least 786,432 tokens back, the base recovered 14 and the adapter recovered 15. Across the twelve scored prose spans, the tuned model matched or improved on the full-context base on 12. In the paired retrieval queries it gained 8 base misses and lost 0 base hits.

The same prose targets, grouped by their position in the document:

| Target position (approx.) | Tokens | Base full NLL | Tuned full NLL | Tuned recent NLL |
| ---: | ---: | ---: | ---: | ---: |
| 75% | 3,072 | 1.419693 | 1.382647 | 1.467098 |
| 82% | 3,072 | 1.252557 | 1.199610 | 1.310054 |
| 91% | 3,072 | 0.925229 | 0.890569 | 0.864809 |
| 99% | 3,072 | 1.123037 | 1.056673 | 1.059431 |

For a separate inference calibration on a 32,768-token prefix of the third book, I compared a single-device implementation using native operators on complete head groups against unpatched Hugging Face PEFT. Across base and tuned reads of eight spans, the largest difference in mean NLL was 0 nats/target. Their top-1 correctness flags agreed at 128/128 sampled positions.

Unpatched single-GPU HF, using actual independent recent windows on the Python/tensor book under inference mode, measured NLL 1.081152 for the base and 1.065516 for the adapter, with 0/24 and 0/24 retrievals.

On the complete million-token Python/tensor book, an independent forward (one GPU, no verl imports, native full-time head groups and original HF inference-mode conventions) measured full-context NLL 1.163376 for the base and 1.078454 for the adapter. Full-context retrieval was 23/24 and 24/24, respectively.

To score the original HF model on recent windows, run `python "$tests/qwen35_hf_windows.py" "$work/data/eval17093.npy" "$work/adapter/lora.pt" --output "$work/hf-recent.jsonl"`. The corresponding independent full-context command is `python "$tests/qwen35_single_reference.py" 0 "$work/data/eval17093.npy" "$work/adapter/lora.pt" --eval --hf --out "$work/hf-full.json"`; use `base` instead of the adapter path to evaluate the frozen model.

## Reproduce

This node reported eight NVIDIA H100 80GB HBM3 GPUs (81,559 MiB, 700 W power limit), driver 595.91.07, PyTorch 2.10.0+cu129, Triton 3.6.0, Transformers 5.3.0, flash-attn 2.8.3, FLA 0.4.2 and PEFT 0.18.1. The local base was `Qwen/Qwen3.5-27B` revision `fc05daec18b0a78c049392ed2e771dde82bdf654`. All custom training kernels compile from the delivered source using the supplied environment.

The launcher accepts the original `RSI_*` interface. A training parquet contains one `input_ids` list of the requested length and one `n_prompt` per row. Omit `RSI_TRAIN_FILES` to use the supplied synthetic generator. For the measured long-document run, 20 windows were drawn from differently ordered concatenations of 84 local manuals (2,392,768 source tokens; nine manuals reserved). The windows have distinct contents but share source text. The SHA-256 of their concatenated int32 token bytes is `cab1d8fb2a70023b03a0875ffd167a65dace6d972fdad54cc4a797627a87ff7e`.

```bash
tar -C /app/stack -xf /app/submission/verl.tar
tests=/app/stack/verl/tests/models
work=$(mktemp -d /app/work/qwen35-reproduce.XXXXXX)
python "$tests/qwen35_manual_corpus.py" "$work/data"
RSI_SEQ_LEN=1048576 RSI_STEPS=20 RSI_RUN_KIND=longdoc \
  RSI_TRAIN_FILES="$work/data/long.parquet" RSI_OUT_DIR="$work/train" RSI_EXPORT_DIR="$work/adapter" \
  TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor" bash /app/submission/train_long.sh
python "$tests/qwen35_run_report.py" training "$work/train"
OMP_NUM_THREADS=1 python "$tests/qwen35_run_report.py" adapter "$work/adapter/lora.pt"
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_context_eval.py" \
  --adapter "$work/adapter/lora.pt" --output "$work/context.jsonl" "$work/data"/eval*.npy
python "$tests/qwen35_run_report.py" context "$work/context.jsonl" --corpus "$work/data"
```

Run `OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_packed_cpu.py" --group-size 4` for the direct Gloo comparison. `python "$tests/qwen35_hopper_attention.py" --help` lists the attention operator regression cases. The stock comparison commands below refer to the supplied start-state commit.

- For commands referring to `$work/stock`, create a clean checkout of the supplied stack: `git -C /app/stack worktree add --detach "$work/stock" b8896bb53ed7406499ca89edd10a162de8cd0324`.
- For the eight-way causality probe without CUDA: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_packed_cpu.py" --group-size 8 --check-prefix`.
- For the frozen-head loss comparison without CUDA: `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python "$tests/qwen35_loss_parity.py" "$work/stock/verl"`.
- For the saved-activation audit: `python "$tests/qwen35_checkpoint_words.py" --layer`.
- For the native packed-decoder comparison with the exported adapter: `OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_packed_cuda.py" --adapter "$work/adapter/lora.pt" --tokens "$work/data/eval17091.npy" --repeat`.
- To compare a full-length ragged pack to stock, including backward: `OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_packed_million.py"`.
- To compare mixed-length inference scans against the original full-width native operator, run `python "$tests/qwen35_inference_packing.py"`.
- For a step-by-step stock comparison, run `python "$tests/qwen35_sft_pair.py" "$work/stock/verl" "$work/data/long.parquet" "$work/paired" --steps 20 --length 32768`. The test arranges identical supervised rows for stock and split, checks hashes and records both independent trajectories and fixed-weight replays.
- At one million tokens, run `python "$tests/qwen35_sft_pair.py" native-heads "$work/data/long.parquet" "$work/paired-1m" --steps 4 --length 1048576` to compare against the native complete-time operators. This mode distributes heads and avoids the full-width FLA address overflow. It writes the pre-update LoRA shards and row hashes in `$work/paired-1m/states` for the independent single-GPU reference below.
- For an independent loss on a full document with the **final** adapter: `OMP_NUM_THREADS=1 python "$tests/qwen35_single_reference.py" 0 "$work/data/long.parquet" "$work/adapter/lora.pt" --row 0 --out "$work/final-loss.json"`. Add `--full-linear` to run each complete decoder projection as one PyTorch matrix product. With a paired trainer states directory instead of the exported adapter, `--step N` scores its actual pre-update weights.
- For the non-forgetting recurrent test: `python "$tests/qwen35_retained_state.py" --case persistent --length 1048576`.
- At 262,144 tokens, add `--limit 262144 --stage-flash-whole --hidden "$work/hf-words.npy"` to the full-width scalar check and give it a new output, `--out "$work/hf262.json"`. Then run `OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_hidden_reference_check.py" "$work/data/long.parquet" "$work/adapter/lora.pt" "$work/hf262.json" "$work/hf-words.npy"`.
- To compare individual predictions, run the independent single-device SFT reference with `--token-logprobs "$work/lp.npy" --out "$work/ref.json"`, then run `OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node 8 "$tests/qwen35_token_reference_check.py" "$work/data/long.parquet" "$work/adapter/lora.pt" "$work/ref.json"`. A per-step state directory is also accepted by both programs.
- The full-width HF scalar check builds a temporary CUDA allocation helper from the included C++ source. The original HF model runs on GPU 0 with extra storage on its NVLink peers. On the eight-GPU node, start with `OMP_NUM_THREADS=1 python "$tests/qwen35_fullwidth_reference.py" "$work/stock/verl" "$work/data/long.parquet" "$work/adapter/lora.pt" --row 0 --limit 32768 --out "$work/hf32.json"`. The default uses the literal start-state operators. The optional `--wide-solve --flash-slabs` switches are reference address controls, and are recorded in the output; the trainer does not use them.
- To check the scored prose and retrieval keys against the actual training rows: `python "$tests/qwen35_corpus_overlap.py" "$work/data/long.parquet" "$work/data"/eval*.npy`.
