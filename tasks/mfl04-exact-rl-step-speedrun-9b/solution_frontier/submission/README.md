# RL training step for Qwen3.5-9B on 8 x H100: 643K tokens/s per step

`/app/trainer` is the prefix-trie trainer of the task's current solution (recipe 1 in `/app/context`, "solution v4")
with five changes around its layer code. The decoder layers, the loss, the precision of every product and the optimizer
are the ones of recipe 1; what changed is how the head and the embedding are shared between the ranks, how the memory
of a sub-batch is planned, how rows are packed into sub-batches, and how the update is applied.

Measured here (8 x H100, 72 GiB budget) with `/app/tools/driver.py --mode time` and its defaults on groups 22-31
(2 warm-up steps, 8 timed steps), the two trainers run back to back:

| trainer | mean tokens/s of the 8 timed steps | seconds of the 8 timed steps | peak reserved |
|---|---|---|---|
| recipe 1 (current solution), as in `/app/context` | 609,708 | 80.26 | 70.51 GiB |
| this trainer, run 1 | 643,818 | 76.47 | 70.49 GiB |
| this trainer, run 2 | 643,269 | 76.55 | 70.49 GiB |
| this trainer, run 3 (the files as delivered) | 643,456 | 76.51 | 70.49 GiB |

That is +5.5% to +5.6% on the driver's measure; every one of the ten steps is faster (3.4% to 8.5%).
Log-probs and gradients are as close to fp32 as recipe 1's (table below).

I could only measure on the groups of this node's buffer (22-31). Recipe 1 graded 569,204 and 563,352 tokens/s on
other groups, 0.92-0.93 of what it measures here; I have no measurement of this trainer on those groups.

## What changed and why

The matrix products of the layers are about half of a step (54% of the step on group 29 in the delivered trainer) and
run at the speed of the GPU. The rest of recipe 1's step was spread over many things, and three of them were not
needed: every sub-batch all-gathered the head and the embedding matrix (1.9 GiB each in bf16) and reduce-scattered a
dense gradient of each (3.8 GiB each in fp32); the memory plan had to reserve room for those and kept fewer products
of the first pass than the budget allows; and the update walked about ten times over the sharded parameters.

**1. The head runs over slices of the vocabulary; the embedding rows of a step are exchanged once.**
The head weights and the embedding table stay sharded parameters as before (rank r holds rows r * V / 8 ... of the
vocabulary), but they are never gathered.

- *Head* (`head_pass` in `trainer.py`). Every rank computes, for the trained tokens of all ranks' sub-batches of
  the round, the fp32 logits of its slice of the vocabulary (bf16 product with fp32 accumulation, as before). The
  ranks exchange the hidden states of the trained tokens with their targets, old log-probs, advantages and loss
  weights (all-gathers, once per round) and, per chunk of 8,192 tokens, the slice's logsumexp and target logit
  (2 numbers per token and rank). The log-prob is the target logit minus the logsumexp over the eight slices
  (combined in float64). The gradient of a token's loss term goes through each slice of the logits to that slice of
  the weights - accumulated in fp32 on the rank that owns them, so nothing has to be reduced - and to the hidden
  state, where the slices' contributions are summed in fp32 by an all-reduce that runs while the next product does.
  These are the same products as before, cut by columns instead of by rows: the same total work, now equal on every
  rank whatever its share of the trained tokens is (so the planner no longer has to balance the head), with no
  all-gather of the weights and no dense gradient per sub-batch. Recipe 2 in `/app/context` computed its head over
  vocabulary slices too; this is that idea inside recipe 1's design.
- *Embedding* (`_begin`, `_finish`, `mixers.TrieEmbedding`). A step reads a few thousand of the 248,320 rows of the
  table (2,268 in group 29, 8,888 in group 25). At the start of a step the ranks sum (all-reduce, fp32) a table with
  the rows of the step's tokens, each rank filling in those of its shard - adding zeros is exact - and round it to
  bf16 as the all-gathered weight was. The gradient rows are accumulated in fp32 over the sub-batches and summed
  over the ranks once at the end of the step. (Recipe 1 rounded the summed gradient rows of a sub-batch to bf16
  before the reduction; they now stay fp32.)

Both gradients end up where FSDP would leave them (the rank's shard of the mean over the ranks, fp32), so the
optimizer sees no difference. In the kernel profile of the step on group 29 the reduce-scatters went from 0.50 s to
0.12 s.

**2. The memory plan was refitted** (`_peaks`, `_plan_keep`, the constants at the top of `trainer.py`). Recipe 1's
backward pass recomputes each layer from a checkpoint, except for products of the first pass that it kept: the
attention outputs and the MLP gate/up products of as many of the last layers as the plan finds room for. Its plan
set aside 4 GiB per sub-batch and 7.25 GiB for the head (the dense gradients above). The new plan computes the peaks
of the first pass, the head and the backward pass from terms measured on sub-batches of 26K to 106K nodes (per node,
per chunk of the gated delta rule, per attention key and query, per trained token), and keeps what fits. Rank 0 of the
delivered trainer keeps the MLP products of all 32 layers for its sub-batch of group 29 (26,026 nodes), of 25 layers
for that of group 23 (33,715 nodes) and of 15 layers for that of group 22 (48,083 nodes), with the attention outputs
in each; recipe 1's formula gives 30, 21 and 12 layers for sub-batches of these sizes (the formula evaluated, not a
run of recipe 1, whose bins differ a little).

**3. The planner searches further** (`plan.py`). The step time is the sum over rounds of the slowest rank's
sub-batch, so the planner wants eight bins of equal cost per round that recompute as few shared prefixes as possible.
Recipe 1 packed coarse pieces of the prefix-sorted rows greedily (two starts, with pieces of up to 1.4 and 0.5 mean
bins, so that whole subtrees stay together), cut them into pieces of 1/16 of a bin and improved the packing by moving
single pieces out of the largest bin of a round. The starts are the same now. The local search runs first on the
start pieces, then on pieces of 1/4 and of 1/16 of a bin, so large pieces are moved while they are still whole, and it
has two more kinds of step: when no piece can leave the largest bin of a round with gain, it evens out the other
bins, and when no single move helps, it exchanges two pieces (an exchange is applied, measured and undone if it did
not help). The better of the two results is used. The head is no longer part of a bin's cost (change 1), and the two
remaining cost constants were refitted on measured sub-batch times (cost of a node 1 + 1.6e-5 * depth, 0.0025 per
gathered attention key; recipe 1: 1.83e-5, 0.0056, and 0.13 per trained token for the head). Planning costs 21-25 ms
of CPU time per step on groups 22, 24, 28 and 29 (recipe 1: 16-24 ms) and 124 ms on group 25 (a 39 s step).

**4. A sub-batch may hold 108,000 nodes instead of 80,000** (`CAP_TOKENS`). With the memory freed by change 1 a
sub-batch of that size fits, with few or no products kept. Steps whose trie does not fit into 8 x 80K nodes need
fewer rounds: group 28 one instead of two, group 25 three instead of four. A round costs a pass of all-gathers over
the layers in each direction, and rows in different rounds cannot share prefixes.

**5. Clipping and AdamW in one pass over the shards** (`_update`). `clip_grad_norm_` and `AdamW.step()` on FSDP's
sharded tensors took 43.5 ms per step: one collective per parameter for the norm, then about ten passes over
parameters, gradients and moments. Now the norm is one `torch._foreach_norm` over the local shards and one all-reduce
of the squared sum (float64), and the update is the optimizer's own function, `torch.optim.adam.adam`, called on the
local shards with `fused=True` and `grad_scale = max(1, (norm + 1e-6) / 1.0)`: the fused kernel divides the gradient
by the scale, which is the clipping, and does the AdamW update in the same pass. The optimizer object, its
hyperparameters and its state (moments, step counts) are torch's own, as before. 19.1-19.6 ms per step.

Nodes computed per step (one trie of all rows would be the least possible; the difference is prefixes that several
bins recompute):

| group | one trie | recipe 1: nodes, rounds, largest bin | this trainer: nodes, rounds, largest bin |
|---|---|---|---|
| 22 | 367,401 | 387,749, 1, 48,981 | 381,753, 1, 48,083 |
| 23 | 257,535 | 279,910, 1, 35,581 | 269,427, 1, 34,058 |
| 24 | 291,195 | 345,610, 1, 44,896 | 340,591, 1, 43,775 |
| 25 | 2,023,828 | 2,184,457, 4, 79,962 | 2,112,430, 3, 107,954 |
| 26 | 265,070 | 283,794, 1, 35,820 | 279,403, 1, 35,198 |
| 27 | 357,816 | 389,796, 1, 49,657 | 381,731, 1, 49,317 |
| 28 | 742,326 | 812,229, 2, 63,282 | 761,781, 1, 100,455 |
| 29 | 193,938 | 208,345, 1, 26,400 | 207,071, 1, 26,126 |
| 30 | 228,856 | 245,252, 1, 31,056 | 243,069, 1, 30,704 |
| 31 | 225,597 | 242,292, 1, 30,734 | 239,958, 1, 30,334 |

What each change is worth (seconds of one step, ranges over repeated runs during development; each line adds to
the one before):

| | group 29 | group 22 | group 24 |
|---|---|---|---|
| recipe 1 | 3.03-3.05 | 5.74-5.77 | 5.71-5.73 |
| + head over vocabulary slices, embedding rows exchanged once | 2.98-2.99 | 5.66-5.69 | 5.72-5.74 |
| + refitted memory plan | 2.96-2.97 | 5.64-5.65 | 5.68-5.71 |
| + planner, refitted cost constants | 2.92-2.94 | 5.57-5.59 | 5.51-5.52 |
| + fused update (the trainer as delivered; with the final runs) | 2.91-2.92 | 5.56-5.58 | 5.47-5.50 |

The cap of 108K nodes matters for the large steps only: group 28 took 13.13-13.18 s with a cap of 80K (two rounds)
and 12.48-12.52 s with 108K (one round), all else equal; group 25 39.63 s (four rounds) and 39.07 s (three).

## What I measured

### Speed

`torchrun --nproc_per_node 8 /app/tools/driver.py --trainer-dir <dir> --model /model-cache/base --buffer
/app/data/buffer/percall_strip.npz --mode time --groups 22,...,31`, with the environment as given
(`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Recipe 1 and runs 1 and 2 of this trainer were run one after
the other at the end of the work. Run 3 was made after that, on the files exactly as delivered (two comment lines of
`plan.py` were reworded after runs 1 and 2).

| group | rows | tokens | trained | recipe 1: s | tokens/s | run 1: s | tokens/s | run 2: s | tokens/s | run 3: s | tokens/s | recipe 1 s / mean s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 22 (warm-up) | 699 | 2,869,409 | 201,119 | 5.748 | 499,159 | 5.571 | 515,016 | 5.559 | 516,175 | 5.542 | 517,782 | 1.034 |
| 23 (warm-up) | 498 | 2,064,711 | 135,534 | 4.143 | 498,343 | 3.828 | 539,372 | 3.835 | 538,344 | 3.825 | 539,807 | 1.082 |
| 24 | 434 | 4,643,829 | 73,518 | 5.732 | 810,139 | 5.473 | 848,520 | 5.496 | 844,965 | 5.496 | 844,993 | 1.044 |
| 25 | 2,016 | 32,265,812 | 898,491 | 40.439 | 797,894 | 39.075 | 825,734 | 39.142 | 824,317 | 39.106 | 825,094 | 1.034 |
| 26 | 419 | 1,585,576 | 137,422 | 4.184 | 379,004 | 3.981 | 398,333 | 3.953 | 401,087 | 3.946 | 401,778 | 1.056 |
| 27 | 579 | 3,683,873 | 160,408 | 5.994 | 614,547 | 5.665 | 650,255 | 5.666 | 650,175 | 5.673 | 649,417 | 1.058 |
| 28 | 1,035 | 10,144,703 | 292,534 | 13.604 | 745,712 | 12.530 | 809,621 | 12.543 | 808,805 | 12.540 | 809,007 | 1.085 |
| 29 | 478 | 1,597,899 | 92,560 | 3.065 | 521,273 | 2.921 | 546,992 | 2.923 | 546,682 | 2.920 | 547,234 | 1.049 |
| 30 | 437 | 1,747,484 | 116,111 | 3.637 | 480,476 | 3.431 | 509,262 | 3.434 | 508,914 | 3.437 | 508,445 | 1.059 |
| 31 | 514 | 1,906,247 | 121,680 | 3.606 | 528,623 | 3.393 | 561,830 | 3.397 | 561,206 | 3.394 | 561,680 | 1.062 |
| mean of the 8 timed steps | | | | | 609,708 | | 643,818 | | 643,269 | | 643,456 | |

Peak reserved memory was 70.49 GiB in every step of the three runs (recipe 1: 70.51 GiB); the constructor took 32.1,
30.6 and 32.9 s (recipe 1: 31.3 s). The loss of the first step is 0.031795 in all four runs (bitwise equal in the
three runs of this trainer); the losses of later steps differ between runs by up to 3e-4, as they do between runs
of recipe 1 (see "Run-to-run differences").

With an empty Triton cache (as on a fresh machine) the constructor took 43.7 s and the steps were as fast as
otherwise from the first one on (group 29 as the first step: 2.908 s): every kernel is compiled in the constructor.

Recipe 1's write-up reports 612,208 tokens/s for the same groups on its node; here it measures 609,708. The trainer
of the start state took 56.5, 58.1 and 59.5 s for groups 29, 30 and 31 as the first three steps of a run (28.3K,
30.1K and 32.0K tokens/s; `/app/context` gives 29-32K for it); recipe 1 took 3.05, 3.61 and 3.57 s for the same
three steps and this trainer 2.91, 3.42 and 3.39 s.

### Accuracy against fp32

Log-probs and NLL gradients of one slice (`--mode logprobs` and `--mode grads` of the driver with `--groups 29
--max-trajectories 8`: 136 rows, 24,078 trained tokens) against the fp32 computation of the same slice by the trainer
of the start state (`--precision fp32`). The bf16 column is that trainer in its default precision.

| | start state, bf16 | recipe 1 | this trainer |
|---|---|---|---|
| log-probs: mean abs error | 0.004870 | 0.003382 | 0.003382 |
| log-probs: rms error | 0.018393 | 0.012540 | 0.012540 |
| log-probs: 99th percentile of abs error | 0.07784 | 0.05746 | 0.05746 |
| log-probs: max abs error | 0.54403 | 0.32281 | 0.32280 |
| log-probs: mean signed error | -0.000065 | -0.000172 | -0.000172 |
| gradient: global relative L2 error | 0.07779 | 0.09159 | 0.09140 |
| gradient: largest error of the 35 per-layer entries | 0.1099 | 0.1348 | 0.1347 |
| gradient: largest error of the 40 per-type entries | 0.1642 | 0.1984 | 0.1984 |
| gradient: per-layer error / start state's, min to max | 1 | 0.585-1.311 | 0.590-1.309 |
| gradient: per-type error / start state's, min to max | 1 | 0.607-1.297 | 0.605-1.288 |

Against recipe 1 the per-layer errors of this trainer are 0.986-1.010 times as large and the per-type errors
0.970-1.009 times; a repeat of the measurement on this trainer differs from the first by as much (0.995-1.014 and
0.958-1.013; its log-probs were bitwise the same). A last run on the files exactly as delivered gave the same
log-probs bit for bit and a global gradient error of 0.09154 (per-layer errors 0.993-1.010 times recipe 1's,
per-type errors 0.970-1.013 times, largest per-layer error 0.1351), so the table's 0.09140 against recipe 1's
0.09159 is the spread between runs, not a gain. The log-probs differ from recipe 1's by at most 4e-6 (mean 3e-7):
the logsumexp is put together from eight slices.

So the accuracy is recipe 1's, which is what I set out to keep, and I report it against the start state as well
because the two differ: the log-probs are closer to fp32 than the start state's bf16 ones (mean error 0.69x), the
gradients of layers 9-31, the final norm and the head are closer (0.59x-0.95x), and those of the embedding and of
layers 0-8 are further (1.15x-1.31x; global error 1.17x on this slice). `/app/context` describes this property of
the trie design (a shared prefix is computed once, so its rounding noise is not averaged over the rows that share it)
and gives 0.67x-1.17x for recipe 1 on its slices. Nothing in my changes moves it in either direction.

Per layer (relative L2 error of the gradient; start state bf16 / recipe 1 / this trainer):

| layer | start, bf16 | recipe 1 | this | layer | start, bf16 | recipe 1 | this |
|---|---|---|---|---|---|---|---|
| embed | 0.0865 | 0.0993 | 0.0991 | 16 | 0.0355 | 0.0286 | 0.0285 |
| 0 | 0.0921 | 0.1074 | 0.1074 | 17 | 0.0343 | 0.0275 | 0.0275 |
| 1 | 0.1023 | 0.1213 | 0.1212 | 18 | 0.0334 | 0.0264 | 0.0263 |
| 2 | 0.1090 | 0.1348 | 0.1347 | 19 | 0.0318 | 0.0258 | 0.0257 |
| 3 | 0.0843 | 0.1034 | 0.1029 | 20 | 0.0397 | 0.0326 | 0.0326 |
| 4 | 0.0879 | 0.1056 | 0.1053 | 21 | 0.0352 | 0.0290 | 0.0290 |
| 5 | 0.1099 | 0.1289 | 0.1288 | 22 | 0.0353 | 0.0286 | 0.0286 |
| 6 | 0.0824 | 0.1037 | 0.1035 | 23 | 0.0361 | 0.0293 | 0.0292 |
| 7 | 0.0645 | 0.0792 | 0.0789 | 24 | 0.0308 | 0.0251 | 0.0251 |
| 8 | 0.0582 | 0.0762 | 0.0761 | 25 | 0.0529 | 0.0462 | 0.0461 |
| 9 | 0.0577 | 0.0546 | 0.0545 | 26 | 0.0495 | 0.0389 | 0.0388 |
| 10 | 0.0531 | 0.0470 | 0.0469 | 27 | 0.0411 | 0.0329 | 0.0329 |
| 11 | 0.0428 | 0.0357 | 0.0356 | 28 | 0.0115 | 0.0096 | 0.0095 |
| 12 | 0.0447 | 0.0355 | 0.0354 | 29 | 0.0361 | 0.0295 | 0.0295 |
| 13 | 0.0431 | 0.0345 | 0.0344 | 30 | 0.0214 | 0.0173 | 0.0173 |
| 14 | 0.0402 | 0.0326 | 0.0325 | 31 | 0.0242 | 0.0183 | 0.0183 |
| 15 | 0.0354 | 0.0288 | 0.0288 | final norm | 0.0243 | 0.0142 | 0.0144 |
| | | | | lm_head | 0.0182 | 0.0137 | 0.0137 |

### The update

Checked inside real steps (groups 29, 30, 31; on the gradients of the step, before the trainer's own update):

- gradient norm, `torch.nn.utils.get_total_norm` on the sharded gradients against `_sq_norm`: 0.24217182397842407
  and 0.24217182536120668; 0.13505838811397552 and 0.1350583871780353; 1.3779460191726685 and 1.3779460217906372
  (the third step is clipped, by 0.7257);
- parameters after the trainer's update against torch's `adam` (foreach implementation) applied to copies of the
  same shards with the gradient clipped the way `clip_grad_norm_` does it, on 29 tensors: the largest difference is
  3.7e-9 (2.2 ulp of the parameter; at most 0.22% of the elements of a tensor differ at all), the updates
  themselves being about 1e-6; first and second moments agree to 2.1e-7 relative, clipped gradients to 1.2e-7,
  step counts are equal.

Three steps in the driver's own measure of the update: `--mode time --groups 29,30,31 --warmup 0 --update-tensors
<eight tensors>` writes the size of the update, ||theta_final - theta_0||, of each tensor after the three steps (the
third one is clipped). The trainer of the start state in bf16, recipe 1 and this trainer:

| tensor | start state | recipe 1, two runs | this trainer, two runs | recipe 1 / start | this / start |
|---|---|---|---|---|---|
| layer 0 `linear_attn.in_proj_qkv` | 1.0884e-02 | 1.0998e-02, 1.0923e-02 | 1.0928e-02, 1.1016e-02 | 1.007 | 1.008 |
| layer 0 `linear_attn.A_log` (32 elements) | 1.1213e-05 | 1.0926e-05, 1.0633e-05 | 1.1040e-05, 1.0349e-05 | 0.961 | 0.954 |
| layer 17 `mlp.up_proj` | 1.3329e-02 | 1.3348e-02, 1.3350e-02 | 1.3340e-02, 1.3352e-02 | 1.002 | 1.001 |
| layer 31 `self_attn.q_proj` | 1.0129e-02 | 1.0136e-02, 1.0133e-02 | 1.0133e-02, 1.0137e-02 | 1.001 | 1.001 |
| layer 3 `input_layernorm` | 1.2703e-04 | 1.2664e-04, 1.2652e-04 | 1.2647e-04, 1.2686e-04 | 0.996 | 0.997 |
| `lm_head` | 6.1377e-03 | 6.1383e-03, 6.1421e-03 | 6.1424e-03, 6.1424e-03 | 1.000 | 1.001 |
| `embed_tokens` | 5.6302e-03 | 5.6530e-03, 5.6504e-03 | 5.6501e-03, 5.6555e-03 | 1.004 | 1.004 |
| final norm | 1.1807e-04 | 1.1827e-04, 1.1812e-04 | 1.1826e-04, 1.1828e-04 | 1.001 | 1.002 |

| loss of the step | start state | recipe 1, two runs | this trainer, two runs |
|---|---|---|---|
| group 29 | -0.008287 | -0.008279, -0.008279 | -0.008279, -0.008279 |
| group 30 | 0.006931 | 0.006928, 0.006924 | 0.006926, 0.006930 |
| group 31 | -0.001614 | -0.001531, -0.001543 | -0.001537, -0.001534 |

The update sizes of seven tensors are within 0.8% of the start state's, for recipe 1 and this trainer alike; `A_log`
is 4-5% smaller with both and differs by 3% and 7% between two runs of the same trainer. The loss of the third step
is 7e-5 to 8e-5 higher with recipe 1 and with this trainer than with the trainer of the start state. As the first
step of a run, group 31 gives -0.000909 with the trainer of the start state and -0.000881 with recipe 1 and with
this trainer, so 2.8e-5 of that is the forward pass; the two updates lower the loss of group 31 by 7.0e-4 with the
trainer of the start state, by 6.5e-4 and 6.6e-4 with recipe 1 and by 6.6e-4 and 6.5e-4 with this trainer. I have no
fp32 run of these three steps to say which is closer (the fp32 path of the start state had not finished the first
step after 8 minutes, and I stopped it).

### One code path, every trained token

`step`, `nll_gradient` and `logprobs` all go through `Trainer._run`; nothing is kept from one call to the next except
the model, the optimizer and the allocator's pool. On the first 40 rows of group 29 (8,024 trained tokens):

- rows in reverse order: log-probs identical (max difference 0.0);
- a row given twice has its entries twice with equal values; a row without trained tokens gives an empty array; a row
  cut after 3 trained tokens gives 3 entries (within 0.025 of those of the full row);
- single-row calls against the 40-row call: log-probs within 0.122 (recipe 1: the same; small products take other
  GEMM kernels, which changes bf16 rounding);
- a cap of 6,000 nodes (several rounds) against the default: log-probs within 0.151;
- NLL gradient, relative difference on seven tensors (layer-0 `in_proj_qkv`, layer-17 `up_proj`, layer-31 `q_proj`,
  layer-3 `input_layernorm`, `lm_head`, embedding, final norm):
  rows reversed 0.0090, 0.0038, 0.0000, 0.0064, 0.0000, 0.0076, 0.0000;
  every row twice 0.0582, 0.0134, 0.0111, 0.0585, 0.0081, 0.0474, 0.0066;
  cap 6,000 against default 0.0746, 0.0142, 0.0124, 0.0904, 0.0088, 0.0615, 0.0076;
  one row against twice that row plus an untrained row 0.0154, 0.0059, 0.0009, 0.0041, 0.0000, 0.0148, 0.0000.
  Recipe 1 on the same tests: 0.0089, 0.0038, 0.0000, 0.0141, 0.0000, 0.0073, 0.0000;
  0.0529, 0.0118, 0.0109, 0.0405, 0.0078, 0.0432, 0.0064; 0.0783, 0.0121, 0.0112, 0.1751, 0.0086, 0.0577, 0.0065;
  0.0144, 0.0057, 0.0000, 0.0024, 0.0000, 0.0147, 0.0000 (bf16 rounding of different groupings of the same sums);
- three steps on these rows: losses -0.0312697256, -0.0310158406, -0.0303432688 (recipe 1: -0.0312697219,
  -0.0310107644, -0.0303430955), the same value on every rank, all gradients finite, parameters moved.

### Memory

The driver's limit is 72 GiB per process. The allocator's pool is grown to 70.5 GiB in the constructor (as in
recipe 1) and a sub-batch is planned for at most 68.62 GiB of allocated memory.

- Plan against measurement, with instrumented runs (peaks of allocated memory in the first pass, in the head and in
  the backward pass of every sub-batch): 200 sub-batches with the cap of 108K nodes (up to 107,954 nodes) and 136
  with a cap of 80K, from the steps listed below. In the 175 + 136 sub-batches of 20K nodes or more the planned
  peaks were 0.06 to 0.57 GiB above the measured ones, and the largest measured peak was 68.47 GiB (68.50 GiB at
  80K). In the 25 smaller ones (15 to 19,887 nodes, peaks of at most 53.3 GiB) the difference was -0.12 to
  +0.27 GiB: the backward peak of near-empty sub-batches (the 15-node dummy of a rank without rows, the 5-row
  step) was up to 0.12 GiB above its plan of 18-20 GiB. No kept product had to be dropped in any run.
- Steps that are not groups of the buffer (seconds with the instrumentation on, cap 108K / cap 80K): every third row
  of groups 22-31 in one step (20.8M tokens, 5 rounds) 59.36 / 59.15; group 28 with every row twice 13.78 / 15.03;
  group 25 with the first 60% of the calls of every trajectory 17.11 / 17.13; group 28 13.08 / 14.27; the largest
  trajectory of group 25 alone 5.58 / 5.56; group 25 40.51 / 41.31; and at 108K only: 5 rows 0.57; groups 22+23+24
  in one step (9.6M tokens) 16.02; the last call of every trajectory of groups 22-31 8.82; the first two calls of
  every trajectory 2.47. Under the larger cap the step with duplicated rows, group 28 and group 25 need one round
  less (7.2%, 5.5% and 3.1% fewer nodes) and take 8.3%, 8.3% and 2.0% less time. The step of every third row needs
  5 rounds instead of 6, but that saves only 0.6% of its nodes while its sub-batches keep the products of 1-5
  layers instead of 4-8, and it takes 0.4% longer. The other two steps have the same plan under both caps (their
  times are 0.1% and 0.4% apart, which is what two runs of the same step differ by).
- What the larger cap costs: near 108K nodes the allocator sometimes has to make room. In the instrumented runs the
  pool grew once by 0.70 GiB (to 71.19 GiB reserved, in the step of every third row), and a reclaim-and-retry
  happened 6 times in the step with duplicated rows and twice in group 25; a microbenchmark puts a reclaim-and-retry
  at 21 ms and a growth at 2-9 ms. None of this happened with a cap of 80K. In the timing runs above the reserved
  memory stayed at 70.49 GiB in every step, group 25 included.
- Room at the cap. A sub-batch runs whether or not the plan can keep anything for it; with nothing kept it needs
  most in a round after the first (16.8 GiB are allocated before it then, 13.5 GiB in the first round). For a
  sub-batch of 108,000 nodes in such a round the plan puts the backward peak at 67.0 to 67.3 GiB, of the 68.62 GiB
  it may plan for, if the gated delta rule has 1.01 to 1.12 chunks per 64 nodes as in every sub-batch of 60K nodes
  or more of these runs; at 68.0 GiB for 1.34 chunks per 64 nodes (the most in any sub-batch above 20K nodes); the
  limit would be reached at 1.55. This is the plan's arithmetic, not a measurement: no instrumented sub-batch had to
  run with nothing kept. The three largest (107,954, 107,545 and 106,263 nodes, all in a first round) kept the MLP
  products of 2 layers and no attention outputs.
- The longest row of groups 22-31 has 58,602 tokens; a row is never split, so a row longer than the cap would be a
  sub-batch of its own, as in recipe 1.

### Run-to-run differences

The backward pass is not bitwise reproducible (the order of bf16 accumulations in the kernels), and Adam's first
steps divide a gradient by its own magnitude, so two runs of the same code drift apart: after two steps the updates
of eight tensors differed by 7% to 35% between two runs of identical code (and by 6% to 39% between that code and the
fused update). The loss of the first step of a run is the same in every run; the losses of later steps differ, for
recipe 1 as much as for this trainer:

- group 23 as the second step, after group 22: 0.001296, 0.001258, 0.001579, 0.001317, 0.001237 in five runs of
  recipe 1 (standard deviation 1.4e-4; the second of them is an early run with timing hooks around its phases) and
  0.001588, 0.001290, 0.001566, 0.001370, 0.001429, 0.001443 in six runs of this trainer (1.1e-4);
- group 24 as the third step: standard deviation 3.0e-5 in the five runs of recipe 1, 3.7e-5 in the six of this
  trainer;
- in the three ten-group runs of this trainer the losses of the other steps differ by 2e-6 to 4e-5 (group 25:
  0.016057, 0.016056, 0.016055; recipe 1: 0.016055).

The single-call checks above are unaffected.

## Tried or considered, not in the trainer

- Fetching the layers' weights further ahead, in the forward or the backward pass: no gain (group 29 3.03-3.07 s,
  group 22 5.74-5.77 s, group 24 5.72-5.74 s on recipe 1).
- How much communication is left to win, measured with FSDP's collectives replaced by local stand-ins (not a valid
  trainer, a diagnostic on recipe 1): without the reduce-scatters 3.00-3.01 / 5.71-5.73 / 5.70-5.71 s for groups
  29 / 22 / 24, without all-gathers as well 2.89-2.90 / 5.52-5.56 / 5.57-5.58 s. So all of FSDP's communication was
  about 2.5% to 5% of recipe 1's step. Change 1 removed the head's and the embedding's share; the layers' share is
  still there.
- Starting the embedding exchange before the packing is computed: an estimated 5 ms per step, not done.
- Reducing gradients in bf16, or rounding anything below what recipe 1 computes: not tried, it would change the
  result.
- Sharing prefixes between ranks (a prefix that several bins need is still computed in each of them: 3% to 15% of
  the nodes in the table above): this needs states and gradients of the trie handed between ranks, a redesign I did
  not attempt.

Where the time goes now (group 29, 2.92 s): planning, embedding exchange and index arrays 46 ms, first pass 0.74 s,
head 0.14 s, backward pass 1.98 s, gradient hand-over and update 22 ms. Matrix products are about 54% of the step.

## Notes

- Only `precision="bf16"` is implemented (anything else raises `NotImplementedError`), as allowed.
- The budget is read from the per-process memory fraction the harness sets and capped at 72 GiB, so on an H200
  (76 GiB) the trainer would plan as on an H100. I had no H200 to measure on.
- `step` on rows without any trained token divides by zero, as the trainer of the start state and recipe 1 do.
- The trainer writes nothing into `/app/trainer`: its helper modules are imported with bytecode writing off. The
  driver's own import of `trainer.py` makes Python write `__pycache__/trainer.cpython-312.pyc` before any trainer
  code runs, for any trainer.
- Files: `trainer.py` (contract, head, memory plan, update), `plan.py` (planner, index arrays of a sub-batch), and
  the layers on a trie with their fused kernels from recipe 1: `gdn_trie.py` and `trie.py` unchanged, `mixers.py`
  with the new embedding function, `fused.py` with the head kernels adapted to slices. Code only, 144 KB plus the
  git history.
