# Qwen3.5-27B LoRA on 1,048,576-token documents (8 x H100, 8-way sequence split)

The launcher trains one complete 1,048,576-token document per optimizer step, split over the eight GPUs
(`engine.ulysses_sequence_parallel_size=8`, the only Hydra override). On this node, a 20-step long-document fine-tune
started with empty Triton/Inductor caches and the original entry point processed **5,216.0 tokens/s over steps 2-20**
(19 x 1,048,576 tokens in 3,819.58 s; mean step 201.03 s, range 200.08-201.95 s; step 1, including cold compilation and
autotuning, 353.83 s). The same code at 983,040 and 786,432 tokens: 178.7 s and 122.5 s per warm step.

```bash
tar -C /app/stack -xf /app/submission/verl.tar
RSI_SEQ_LEN=1048576 RSI_STEPS=20 RSI_RUN_KIND=longdoc RSI_TRAIN_FILES=/path/to/rows.parquet \
  RSI_EXPORT_DIR=/path/to/adapter bash /app/submission/train_long.sh
```

Rows are `input_ids` lists of exactly `RSI_SEQ_LEN` tokens with `n_prompt` (without `RSI_TRAIN_FILES` the launcher uses
the supplied generator). Claims: 1,048,576, 983,040 and 786,432 tokens; the long-document kernels need a multiple of
32,768 tokens, other lengths and packed rows use the generic split path. `model_env` sets `FP8OPUS_QWEN35_VARLEN=1`, the
start state's packed-sequence Qwen3.5 path (the name has nothing to do with FP8). Nothing is quantized: frozen BF16 base,
BF16 compute, rank-16/alpha-32 LoRA on every text linear layer, the original loss, optimizer and schedule, all from the
supplied entry point. The launcher caps PyTorch's caching allocator at 90 % of the device (headroom for the driver's
autotuning workspaces on a cold start) and keeps the caller's `RSI_*` values.

## What the split does (starting point: recipe 1 of the supplied context)

I started from recipe 1 (gpt-6-2-astra, graded 4,651 tokens/s): each rank holds a contiguous eighth of the tokens and,
inside full attention and Gated DeltaNet, an all-to-all gives each rank complete sequences for a subset of heads (3 query
heads and their shared KV head; 2 key and 6 value DeltaNet heads), with convolution, recurrent state and causal attention
reset at the packed-document boundaries derived from the restarting position ids. Labels are shifted on the whole pack
before slicing. Checkpointed layer inputs are stored losslessly (BF16 codec) in HBM and pinned host memory, saved attention
outputs and FP32 log-sum-exps mean checkpoint replay never recomputes attention, and DeltaNet replays its segments from
saved FP32 states. Every decoder layer is called as a module. The direct `apply_monkey_patch(model, ulysses_sp_size=W,
use_remove_padding=True)` call on a `Qwen3_5TextModel` returns each rank's contiguous slice (ceil(L/W) tokens per rank,
the last slice shorter) and runs on CPU/gloo in float32 (PyTorch SDPA per document; FLA operators only through
`causal_conv1d`, `chunk_gated_delta_rule` and `build_cp_context`).

Recipe 1 measured on this node: 226.6 s per 1M step (profiled), of which attention 170 s: Gluon forward 2.79 s per
layer call, Gluon backward 6.55 s + 1.26 s for the dQ matrix product per call, 16 calls per step.

## Changes (1M step 226.6 s -> 201.0 s)

1. **New attention backward kernel** (`verl/models/transformers/qwen35_attention_backward.py`, Gluon, Hopper). Recipe 1
   had one "scores" warp group feeding two accumulator groups; profiling showed the accumulator groups waiting about a
   third of the time on it. Now two MMA warp groups split the work evenly: group V forms S^T = K Q^T, P^T = exp(S^T - lse)
   and accumulates dV += P^T dO with P^T taken from registers (register-operand wgmma); group K forms dP^T = V dO^T,
   reads P^T (BF16) from shared memory, forms dS^T = P^T (dP^T - delta) and accumulates dK += dS^T Q from registers. A
   producer warp TMA-loads Q, dO, lse (pre-scaled by log2 e) and delta, and TMA-stores dS^T for the dQ matrix product
   (cuBLAS, FP32 accumulation over key tiles, one BF16 rounding at the end). Key tiles of 16,896 keys give
   3 x 264 = 792 thread blocks per launch, six full waves on 132 SMs. Fully masked blocks of diagonal tiles are skipped
   (a small kernel zeroes their dS). The softmax scale is applied to dQ and dK once in FP32, as FlashAttention-2 does, and
   the three query heads' dK/dV are summed in FP32 before rounding, so the all-to-all returns one KV head instead of
   three. Isolated, one rank's three heads at 1M: 7.73 s per call (recipe 1) -> 6.76 s.
2. **FlashAttention-3 forward** from the installed vLLM (`torch.ops._vllm_fa3_C.fwd`, prebuilt) for the long
   single-document case: 2.74 s -> 2.29 s per call at 1M. Its LSE feeds the backward. (`QWEN35_FA3=0` selects recipe 1's
   FA2-ordered Gluon forward.)
3. **Fused LoRA projections for long shards** (`qwen35_lora_linear.py`, `qwen35_lora_mlp.py`): for >= 65,536 local tokens
   the adapter product is added in the epilogue of the B product (`addmm_`, alpha = scaling) instead of a scale kernel
   and an add kernel; in backward the scale (2, exact) is folded into the rank-16 products and the adapter input gradient
   is accumulated into the base product. The tiled SwiGLU MLP backward is explicit matrix products with FP32
   accumulation of the adapter gradients over tiles. Shorter inputs use PEFT unchanged.
4. **Host offload budget from the cgroup** (`host_budget()` in `qwen35_checkpoint.py`): container limit minus committed
   memory minus a 32 GiB reserve, shared by the local ranks, at most 56 GiB per process (recipe 1: fixed 53 GiB). Decided
   once per process before the first pinned allocation. 132 decoder calls per step instead of 135.

Profile of a warm 1M step with these changes except the 16,896-key tiles (rank 0, main stream busy 199.8 of 201.2 s;
the key tiles later saved about 1 s per step): attention backward kernel 89.8 s, dQ products 26.0 s, FA3 forward 37.0 s, other matrix products 26.0 s, DeltaNet kernels 7.5 s, elementwise/codec
9.1 s, all-to-all 3.4 s, host copies 1.2 s. The GPUs run at their 700 W limit (about 1.4-1.6 GHz) for most of the step,
so the step is power bound; the slowest of the eight GPUs sets the pace.

Tried and dropped (measured no gain or a loss at 1M): K in registers for S^T (more register pressure, no speedup);
unrolling two iterations per trip to overlap dV/dK products with the next score product (slower); FP32 P shared between
the two groups (exact dS, but 6 % slower than BF16 P); writing dS from registers with ordinary stores (slower than TMA);
two CUDA streams running alternate tile pairs and their dQ products (slower); FA3 `pack_gqa` (no change); overlapping the
DeltaNet qkv all-to-all with the gate/decay projections and prefetching host-stored attention outputs one checkpoint
early (no measurable change); larger chunks in the fused loss (< 0.1 s).

## Measured 20-step run (1,048,576 tokens, cold caches, original entry point)

| | value |
| --- | ---: |
| tokens/s, steps 2-20 | **5,216.0** |
| mean / min / max step (s) | 201.03 / 200.08 / 201.95 |
| step 1 incl. cold compilation and autotuning (s) | 353.83 |
| PyTorch peak allocated / reserved (GiB, max over ranks and steps) | 58.02 / 71.25 |
| memory outside the allocator (GiB) | 6.25 |
| highest sampled device use (NVML every 4 s, MiB of 81,559) | 79,321 |
| highest sampled committed host memory (cgroup anon + shmem, GiB of 512) | 468.2 |
| decoder-layer calls per step / tokens per call per GPU | 132 / 131,072 |
| supervised targets per step | 1,048,575 |

Training data: 20 windows of 1,048,576 tokens from a 22M-token corpus of local text (Python sources and documentation on
this node). Losses, steps 1-20: 0.5304, 0.5742, 0.5445, 0.4964, 0.5208, 0.4954, 0.5037, 0.4435, 0.4773, 0.4881, 0.5077,
0.5171, 0.4341, 0.4771, 0.4642, 0.4884, 0.4376, 0.4458, 0.5018, 0.4845. An earlier 20-step run of the same code before
the 16,896-key tiles and the triangular zeroing measured 5,190.2 tokens/s (mean 202.03 s) with losses within 5e-4 of
these. Both 20-step runs exported 992 adapter tensors; all 496 B matrices in all 64 layers were nonzero (smallest norm 0.0096).

A second cold-cache 20-step run of the same code on the launcher's default synthetic rows (`make_rows.py`, random words,
`longdoc` schedule) measured 5,230.6 tokens/s (mean 200.47 s, range 199.51-201.33 s; step 1 352.39 s; peak allocated /
reserved 58.04 / 71.25 GiB; highest sampled device use 79,319 MiB; committed host memory 466.9 GiB).

Other lengths (same code, 2-step runs, natural text): 983,040 tokens 178.70 s for the warm step (5,501 tokens/s, peak
allocated 52.9 GiB); 786,432 tokens 122.45 s (6,422 tokens/s, 53.6 GiB).

## Equivalence

* **Stock unsplit trainer vs split, 32,768 tokens, `longdoc`, 8 steps**, the same natural-text row in every step (eight
  data-parallel copies for the stock SP=1 run). Steps 1-2 equal to all printed digits (0.5732729). Maximum
  |stock - split| over the 8 steps 1.25e-3; two runs of the unmodified stock trainer differed from each other by up to
  7.5e-4 on the same steps, and the split lay within 6.0e-4 of the second stock run.
* **Same at 65,536 tokens, `scale` (constant 1e-5), 6 steps.** Step 1 (identical weights): stock 0.6924385, split
  0.6924384. Later steps: |stock A - stock B| up to 1.16e-2 (step 3), |stock A - split| up to 8.9e-3, |stock B - split|
  up to 5.9e-3: Adam's first updates follow gradient signs, so BF16 noise in near-zero gradients moves the following
  losses in the stock trainer itself by as much as between stock and split. At these lengths the split runs the generic
  path (FA2, PEFT); the long-document kernels start at 262,144 tokens.
* **Direct calls on CPU/gloo, float32** (`tests/special_distributed/qwen35/direct_equivalence_cpu.py`, PyTorch versions
  of the FLA convolution, delta rule and CP context): 4 ranks/256 tokens and 8 ranks/203 tokens (uneven last slice),
  packed documents including one-token documents, gradient checkpointing, 8 layers: max output error <= 6e-7, input
  gradient relative L2 6e-8, worst parameter-gradient relative L2 <= 5.7e-6 against separate unsplit documents.
* **Direct calls on GPU, BF16, packed** (`direct_equivalence_cpu.py` without `--cpu`, `--native-heads`): 27B head
  counts and dimensions, 4 layers, 8,197 tokens over 8 GPUs (uneven last slice), packed documents including one-token
  documents and resets next to shard boundaries, checkpointing: hidden states identical to the unsplit start-state model
  (max abs error 0), input-gradient relative L2 1.3e-3, worst parameter-gradient relative L2 6.5e-3 (a norm weight).
* **GPU, BF16, the long-document path** (`split_vs_unsplit_gpu.py`): 2-layer Qwen3.5 with the 27B head shapes, PEFT
  LoRA, gradient checkpointing, one 262,144-token document, split over 8 GPUs vs the start-state unsplit model on every
  GPU: hidden-state relative L2 1.9e-3 (FA3 vs FA2 rounding; exactly 0 with the FA2-ordered Gluon forward), input
  gradient relative L2 7.1e-3, worst LoRA-gradient relative L2 8.8e-3, gradient cosine 1.000000.
* **Attention backward vs an FP32 reference** (`attention_backward_reference.py`, 32,768 tokens, 3 heads sharing a KV
  head), relative L2 of dq/dk/dv: FlashAttention-2 2.40e-3/2.92e-3/2.87e-3; this kernel 2.93e-3/2.91e-3/2.31e-3 (dq is
  slightly noisier because dS uses BF16 P; dk/dv are more accurate than FA2 because the heads are summed in FP32).

## Long context after fine-tuning

Three held-out 524,288-token documents (sources not used for training: vLLM, Triton, NumPy, SciPy, SymPy, pandas code)
with 16 planted `password for account K<id> is <word>` facts at 2-90 % depth (>= 65,731 tokens before the queries) and
16 queries at the end. NLL over 4 x 1,024 late targets (spans ending at 70, 80, 90 and 100 % of the body), full context
vs a 2,048-token recent window; base model vs the adapter exported by the measured 20-step run, applied unmerged in BF16
and evaluated with the same split forward under `no_grad`:

| document | base full | base window | LoRA full | LoRA window | retrieval base / LoRA (full) | window |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.4984 | 0.5760 | 0.4559 | 0.5616 | 16/16 / 16/16 | 0, 0 |
| 1 | 0.6309 | 0.6357 | 0.6020 | 0.6110 | 16/16 / 15/16 | 2, 1 |
| 2 | 0.6314 | 0.6921 | 0.6245 | 0.6877 | 16/16 / 16/16 | 0, 0 |

The adapter predicts every document better with full context than with the recent window and better than the base with
full context. Its single retrieval miss is an exact BF16 logit tie between the answer and another token (answer
log-probability -0.70; mean answer log-probability on that document -0.098 vs -0.084 for the base); on the first query of
the same document it widened the base's margin from 0.69 to 2.25. The adapter of the earlier 20-step run (5,190.2
tokens/s) retrieved 48/48 with full-context NLLs 0.4559, 0.6021, 0.6252. Both models retrieve nothing beyond chance from
the recent window. (1M-token documents did not fit next to a replicated 54 GB model in this evaluation script, so it used
524,288.)

## Files

`verl/models/transformers/`: `qwen35_sequence_parallel.py` (split, exchanges, tiled MLP and norm wrappers),
`fp8opus_qwen35_varlen.py` (packed boundaries, DeltaNet head exchange), `qwen35_attention_backward.py` (backward kernel),
`qwen35_checkpoint.py` (checkpoint/attention-output storage, FA3 forward, host budget), `qwen35_bf16_storage.py`
(lossless codec), `qwen35_delta_state.py` (DeltaNet replay states, bounded FLA backward autotuning),
`qwen35_lora_linear.py`, `qwen35_lora_mlp.py`, `qwen35_swiglu.py`, `qwen35_rms_norm.py`, `qwen35_inference.py`,
`qwen35_attention_forward.py` (recipe 1's FA2-ordered forward, fallback), `qwen35_profile.py` (optional profiler,
`QWEN35_PROFILE_STEP`), plus `monkey_patch.py`, `dense_common.py`, `utils/experimental/torch_functional.py` and
`workers/engine/fsdp/transformer_impl.py` (local next-token targets, no unused entropy). Tests and the evaluation script
inputs are under `tests/special_distributed/qwen35/`.
