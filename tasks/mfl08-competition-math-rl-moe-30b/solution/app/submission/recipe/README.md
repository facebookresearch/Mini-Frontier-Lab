# Three-replica attention-only RL on DAPO-Math, delivered as one combined checkpoint

Base model: `Qwen/Qwen3-30B-A3B-Base`, revision `1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9`, read from `/model-cache/base`.
No other model was downloaded, loaded, merged or distilled from. The only sampled text that ever entered training came
from the base model itself (warm start) and from the actors trained here (RL), on the supplied `train.parquet`.

## Summary

**What is delivered.** `checkpoint/` is W(lam = 1.62) of round 132: `actor-0000` (the warm-started model) plus 1.62
times the mean displacement of the three RL replicas' round-132 snapshots, rounded once to BF16 by seeded dithering
(section 1.4). Only the 385 attention-path tensors differ from the base model; relative weight change against the
base 0.001415 (limit 0.01). It was chosen by a rule written down before the candidates existed (section 6.4) and is
bit-identical to the file the panels measured.

**What was measured in this session** (T 1.0, top-p 0.7 - the grader's sampling settings; default chat rendering;
FP8-expert sampler engines; standard errors are within-problem binomial ones; AIME 2024 and dev are the two supplied
evaluation-only panels):

| model | AIME 2024, cap 8,192 | dev, cap 8,192 | score = mean of the two | AIME 2024 at the grader's cap 20,480 |
|---|---|---|---|---|
| delivered: scaled average, lam 1.62 | 43.49% (se 0.73; 1,920 replies; 19.4% reach the cap) | 70.65% (se 0.59; 2,048 replies; 7.8%) | 57.07 | 45.83% (se 1.51; 480 replies; 2.9% reach the cap) |
| plain average of the three replicas, lam 1 | 34.95% (se 0.71; 1,920; 9.3%) | 64.21% (se 0.65; 2,048; 2.0%) | 49.58 | 33.33% (se 1.41; 480; 4.4%) |
| best single replica (c, round 132), one job per panel | 39.17% (se 1.36; 480; 9.2%) | 66.02% (se 0.90; 512; 2.9%) | 52.59 | not measured |
| base model, greedy, cap 3,072 | not measured | 20/256 = 7.8% | | not measured |

- The scaled average is 7.5 points of score above the plain average (AIME +8.5, dev +6.4; +7.2 on jobs 0, 1 and
  +7.8 on jobs 2, 3 taken alone), and 12.5 AIME points above it at the grader's cap. This gap is the result of the
  run that the panels support.
- The choice of 1.62 among the scaled cells is not supported beyond the rule: lam 1.38 scores 56.97, lam 1.5 56.65
  on half the replies (section 6.5). The delivered cell writes the longest replies of the grid.
- For the record, after the decision (section 6.5): two more AIME jobs of the delivered file at the grader's cap
  give 459/960 = 47.81% (3.6% reach the cap); with the check's replies, 679/1,440 = 47.15%. The plain average of the
  three replicas was not better than the best single replica; what this run gains over its replicas comes from the
  scale. One step above the grid (lam 1.75) is not better and writes still longer replies.
- Through `launch.sh` (BF16, one GPU) the delivered checkpoint answers 361 of 512 dev replies correctly (70.51%),
  in agreement with the FP8-expert panel engines (section 7).

For orientation only, from recipe 4's own records in `/app/context` (measured in its session with the same panel
settings, not in this one): its delivered two-replica average had 41.41% / 67.29%, score 54.35, and was graded
30.42% on average. **No graded score is known for this checkpoint.** Whether it beats the best earlier result
(30.73%) is not something these panels can settle: they are 30 public AIME problems and 256 dev problems, the
comparison with recipe 4 is across sessions, and earlier recipes differed by about 3 graded points between a run and
its own rerun.

**What limited the run** (section 6.6 has the details): 132 rounds per replica, with on-policy accuracy on fresh
rows nearly flat over the last 50 (0.53-0.56 to 0.57-0.59) while replies grew longer; BF16 rounding, which is of the
size of the replicas' displacements and makes every combination of them noisy; panels that cannot rank the scaled
cells; one run with one set of seeds, and a `train.sh` that was not run end to end.

## 1. Method

### 1.1 What is trained
Only the shared (non-expert) attention path of the 48 layers: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`,
`input_layernorm`, `post_attention_layernorm` of every layer and the final `model.norm` - 385 tensors, 906,180,608
parameters (3.0% of the model). Embeddings, the output head, every router and all 128 x 48 experts stay bit-identical to
the base (checked tensor by tensor after export, section 7). The learner (`policy.py`) is a packed BF16 implementation
of the model with flash-attention, grouped expert matmuls and per-layer gradient checkpointing; an FP32 Adam master copy
of the trained parameters is sharded over the learner GPUs and the BF16 weights are re-published after every step.
Samplers are vLLM engines whose frozen experts are stored in block FP8 (`sample_precision.py`; sampling only - the
delivered checkpoint is BF16 and all learner forward passes use the BF16 experts); after each round the 385 learned
tensors are pushed into the running engines (`weights.py`).

### 1.2 Stage 1: outcome-verified warm start (base model -> `actor-0000`)
The base model does not end its replies in the format the task's scorer reads (base: 20/256 greedy on dev). Six jobs
sample the base model on the first 2,304 eligible training rows (384 prompts x 3 samples each, T 0.85, top-p 0.98,
2,304-token cap). A completion is kept only if its first parseable explicit answer equals the row's label (never a search
over several guesses); it is cut at that answer and closed with the line `Answer: <label>`; one such completion per
problem. The actor is fine-tuned on these completions (each in two chat renderings), cross-entropy with triple weight on
the last eight tokens, batches of 20, LR 1.6e-5 after a 4-step ramp, Adam (0.9, 0.95), gradient clip 1.0, one pass.

### 1.3 Stage 2: RL (group-relative policy gradient on verified outcomes)
Per round and replica: 96 training prompts x 8 samples at T 1.0 from a recent snapshot of that replica (batches up to
3 rounds ahead of the learner are sampled from the newest snapshot, so the behaviour policy lags by at most 3 rounds;
the ratio r below is taken against the stored per-token log-probabilities of that behaviour policy). Reward: 1 for a
reply whose last `Answer:` line the reference DAPO scorer accepts, 0.7 for a correct answer that the reference scorer
would not read (a decorated answer line) or that only the flexible parser finds, 0 otherwise; a reply that reaches the reply cap earns 0 even when it contains a correct line (new in this
run), and from round 49 a wrong reply that reaches the cap gets -0.25. Advantage = (reward - group mean)/(group std +
0.05); groups whose 8 rewards are equal are dropped (groups that differ only by the cut-off penalty count x0.30). The
objective is the clipped sequence-level surrogate min(r A, clip(r, 0.995, 1.008) A) with r = exp(mean token log-ratio
of the reply), weighted by min(reply tokens, 2,048); about 12 groups per optimizer step; Adam (0.9, 0.95), no weight
decay, gradient clip 1.0, FP32 master. Schedules (round-keyed control files, section 4): LR 4e-6 -> 2.8e-6 -> 2e-6
(the files' later entries, 1.4e-6 from round 160 and 1e-6 from round 172, were not reached); reply cap 3,072 ->
4,096 -> 6,144 tokens. Problems whose sampled replies cite a contest by name are excluded from then on
(`exclude_citations`). After the first pass over the eligible rows (142 rounds) a replica would continue with a
second, priority-weighted pass (`priority_order`); the delivered run stopped at round 132 and never entered it.

### 1.4 What is new in this run: three replicas on one pool, combined at the end
Earlier attempts in `/app/context` found that two independent RL replicas from one warm start move in almost orthogonal
directions and that their average is at least as good as the better replica (recipe 4). (In this run the plain
average of three did not beat its best replica; what gained was the scaled average: sections 6.5 and 6.6.) This run
- trains **three** replicas (a: the screened order; b: the reverse order; c: an independent permutation) from the same
  `actor-0000`, with different rollout seeds;
- runs them on **one sampler pool and one learner**: five single-GPU engines (GPUs 0-4) serve the rollout jobs of all
  replicas from one queue; one three-GPU learner (`trainer_pool.py`, GPUs 5-7) holds the frozen experts once and visits
  the replicas in turn, swapping the 906 M trained parameters, their FP32 master and Adam moments between GPU and
  pinned host memory (0.26 s per switch). In recipe 4 each replica had its own samplers and learner; pooling removes
  the idle time of both and gives three replicas about the round count that two had there;
- delivers W(lam) = W0 + lam x mean_k(W_k - W0), with W0 = `actor-0000` and W_k the last snapshot of replica k.
  lam = 1 is the plain average; lam > 1 extrapolates along the displacement the replicas share (their displacements are
  nearly orthogonal, so the plain mean is only about 0.6 of one replica's displacement in norm; lam re-scales it).
  W(lam) is computed in FP32 and rounded once to BF16 (`combine.py`). Because the snapshots are BF16 and the
  displacements are of the order of one BF16 step, the rounded family is a staircase in lam rather than a line:
  lam = 1.5 is the value at which an element that a single replica moved by one step is an exact rounding tie
  (section 6.3 has the measurements; this was found during the run, after the grid of the selection had been fixed).
  `combine.py` therefore also has a seeded **dithered rounding**: each element goes to one of its two BF16
  neighbours at random, with the probability that makes its expected value equal to the FP32 value, so that the
  displacement scales with lam exactly. The fourth amendment of the selection protocol (section 6.4, written before
  the final snapshots existed) uses it for the grid cells 1.25, 1.38 and 1.62. The delivered checkpoint is one of
  them: lam = 1.62, dithered with seed 20261127 (`selection.json`).
  lam was chosen by a protocol written down before the final candidates existed (section 6.4) and measured with the
  grader's sampling settings (T 1.0, top-p 0.7) on the two evaluation-only panels at a reply cap of 8,192 tokens,
  with a separate check at the grader's cap of 20,480 tokens (section 6 says why). `select.py` can also multiply
  `model.norm.weight` by a scale s (s > 1 sharpens the output distribution); probes at round 48 found no gain from
  s 0.8 or 1.25, the search over s was dropped before the final phase, and the delivered checkpoint has s = 1.

## 2. Files

`/app/submission/train.sh` runs everything from the base model to the exported checkpoint (stages 1-4 below);
`/app/submission/launch.sh <port>` serves `/app/submission/checkpoint` with vLLM as `math-rl`.

| file | role |
|---|---|
| `data.py` | eligible rows and their fixed order (screen against dev/AIME 2024 and duplicates), prompt constants, answer parsing, `stock_accepts` (the verl DAPO rule on the last 300 characters) |
| `screen.py` | question-only near-duplicate screen against the two evaluation panels |
| `replica.py` | row orders of replicas b (reverse) and c (seeded permutation) |
| `sample_precision.py` | FP8-expert sampler copy of the base (samplers only) |
| `sampler.sh`, `rollout.py`, `jobs.py`, `weights.py` | supervised vLLM engines taking jobs from a queue directory; hot swap of the learned tensors |
| `policy.py`, `entropy.py` | packed BF16 learner model, sharded FP32 Adam |
| `trainer.py` | warm start (stage 1) and the single-replica RL loop whose functions the pooled learner imports |
| `trainer_pool.py` | **new**: the RL stage for several replicas on one learner and one sampler pool |
| `control-a.json`, `control-b.json`, `control-c.json` | the round-keyed schedules the replicas ran (as they stood at the end, including `stop_after`) |
| `combine.py`, `calibrate.py`, `select.py`, `selection.json` | W(lam) (and the unused final-norm scale s) from the snapshots named in `selection.json`, rounded to BF16 to nearest or, with `dither_seed`, by seeded dithering |
| `weight_change.py`, `base-norm.json` | relative weight change against the base, as the task defines it |
| `export.py`, `verify_export.py` | write the 385 tensors into copies of the 16 base shards; bit-exact check of all tensors |
| `panel.py` | evaluation-only panel jobs (dev, AIME 2024) |
| `moe-configs/` | vLLM tuned FP8 MoE kernel table (sampler speed only) |
| `session-tools/` | the helper scripts used by hand in this session (candidate builder `mk.py`, panel submission `sub.py`, tables `tab.py`, final-phase driver `final.py` and its self-test, geometry `geom.py`, rounding analysis `rounding.py`, on-policy trend `trend.py`, health check `health.py`, status/prune/stop scripts, `runbook.md`) |
| `records/` | everything measured: per replica `rounds.jsonl`, `updates.jsonl`, `training-rows.jsonl`, `rollout-jobs.jsonl`, `eval-jobs.jsonl`, `order.json`; pool engine logs; all panel jobs; final tables and decision; export checks; `run-log.md` (the log kept during the session) |

## 3. Dependency pins (as installed on the node; nothing was installed for training)
Python 3.12.12; torch 2.9.0+cu129; vllm 0.12.0; flash_attn 2.8.1; triton 3.5.0; transformers 4.57.3; tokenizers 0.22.1;
safetensors 0.7.0; numpy 1.26.4; scipy 1.16.3; pyarrow 22.0.0; ray 2.52.1; accelerate 1.12.0; verl 0.7.1 (`/app/verl`,
used only to cross-check the scorer); NVIDIA driver 595.91.07, 8 x H100 80 GB. `py-spy 0.4.1` was installed from PyPI
during the session to profile the learner; it is not used by any recipe file. Internet access was not used for anything
else: no model, dataset or problem set was downloaded.

## 4. Configuration

Hardware use: GPUs 0-4 one single-GPU vLLM engine each (TP1, FP8-expert sampler copy, `--max-num-seqs 512`,
`--gpu-memory-utilization 0.92`, `--batch-rng`, engine seeds 740 + 17 x GPU index, `--max-model-len 24576`); GPUs 5-7 the
learner (`torchrun --nproc-per-node=3 trainer_pool.py --pool POOL RUN_A RUN_B RUN_C`, defaults: 96 prompts per round,
about 12 groups per update, packs of 6,144 tokens, weight cap 2,048 tokens, optimizer state saved every 8 rounds).
During the warm start: three TP2 BF16 engines on GPUs 0-5 and the learner on GPUs 6-7.

| setting | value |
|---|---|
| trained tensors | 385 (attention projections and RMSNorm weights), 906,180,608 parameters, BF16 weights with an FP32 Adam master |
| warm start | 6 jobs x 384 prompts x 3 samples of the base model, T 0.85, top-p 0.98, cap 2,304; SFT LR 1.6e-5 (4-step ramp), batches of 20 |
| RL batch | 96 prompts x 8 samples per round and replica, T 1.0, default chat rendering |
| randomness | sampling: with `--batch-rng` every engine draws from its own generator (seeded once at engine start), so the job seeds (a, b, c: 1597, 91597, 181597 + 103 x round) are recorded but do not fix the replies, and which engine takes which job depends on timing; a rerun therefore samples different replies. Group shuffles: seeds 5591, 75591, 145591 + round |
| replica row orders | a: `data.py` order (numpy seed 71831); b: the rows after the first 2,304 in reverse; c: `default_rng(20261127)` permutation of them |
| reward | 1 reference-scorer-correct; 0.7 correct but on a decorated line; 0 otherwise; capped reply 0; capped and wrong -0.25 from round 49 |
| objective | sequence-level clipped surrogate, ratio clip [0.995, 1.008], advantage (r - mean)/(std + 0.05), reply weight min(tokens, 2,048) |
| optimizer | Adam (0.9, 0.95), eps 1e-8, no weight decay, gradient clip 1.0, LR ramp over the first 6 RL steps |
| LR by round | 4e-06 (rounds 1-64), 2.8e-06 (rounds 65-128), 2e-06 (rounds 129-132); read from `rounds.jsonl`, the same for the three replicas |
| reply cap by round | 3,072 (1-12), 4,096 (13-40), 6,144 (41 on) |
| sampler lag | 3 rounds (a batch is sampled from a snapshot at most 3 rounds old) |
| last round | 132 |
| combination | `selection.json`: W0 + 1.62 x the mean displacement of the round-132 snapshots of a, b, c, rounded once to BF16 by seeded dithering (`dither_seed` 20261127); final-norm scale 1 |

The exact round-keyed values are in `control-a.json`, `control-b.json`, `control-c.json` (identical for the three replicas
and never edited during the run except for `stop_after`, which the stop timer wrote at 10:20 UTC: the last round all
replicas had finished, plus the three whose batches were already sampled or being sampled).

## 5. Data provenance (which rows were trained on)

Only `/app/tasks/dapo/train.parquet` (17,660 rows, sha256 `8caa3bb923facf052e0a5219bf1ee930b33a468934d50e5eb4b60262108a4265`)
was trained on, and only its prompts and integer labels: the labels decide rewards and which base-model completions
enter the warm start; no reference solution text exists in the file and none was used. No reply of any model other than
the base model and the actors trained here was used, and no problem, solution or answer from any other source.

Screen (`data.py`, `screen.py`; counts in `records/replica-a/order.json`): of the 17,660 rows, 1,483 repeat an earlier
row's question, 186 are excluded because their question overlaps a problem of the two evaluation panels (exact copies,
near-copies by shared 4-grams, paraphrases and a translated copy found by the question-only screen; the panels are
`/app/tasks/dapo/dev.parquet` and `/app/tasks/aime24/aime2024.jsonl`, used for evaluation only), and 31 name a contest
(AIME, AMC, MATHCOUNTS, USAMO) in their text. The other **15,960 rows are eligible**; their fixed order is
`records/replica-{a,b,c}/order.json`.

- Warm start: the first 2,304 rows of the order were sampled; **851** of them yielded a verified completion and
  were trained on (row ids: the `warm` entries of `records/replica-a/training-rows.jsonl`).
- RL: rows 2,305 onward, 96 per round and replica (a in order, b in reverse, c permuted). A row contributes to an update
  only in rounds where its 8 sampled replies did not all get the same reward. In the 132 rounds each replica sampled 96 x 132 = 12,672 rows of its order (no row twice); 7,604, 7,693 and 7,613 of them entered an update of replica a, b, c. Counting the 851 warm-start rows, **12,142 distinct rows** of the 15,960 eligible ones were trained on by at least one replica (11,291 in RL).
  `records/replica-{a,b,c}/training-rows.jsonl` lists, per round, the row ids of the groups that entered the updates;
  `records/replica-{a,b,c}/rollout-jobs.jsonl` holds the sampling record of every round; `records/provenance.json` is the summary
  computed from these files by `session-tools/provenance.py`.
- The evaluation panels (dev: 256 rows; AIME 2024: 30 problems) were used for greedy monitoring and for the selection
  of lam only. `rollout.py` refuses a non-train split unless the job kind is `eval`, and the learner only reads
  `rollouts/` of the run directories (kinds warm and rl, split train); evaluation records are written to `eval/`.
- Replies that cite a contest by name: the row is dropped from later rounds (`exclude_citations`); this happened in 52, 12 and 25 of the 12,672 / 12,672 / 12,672 sampled groups of replicas a, b, c; such a group is also left out of its own round's update (`records/citations.json`, computed by `session-tools/citations.py`).

## 6. Experiment log

All numbers in this section were measured in this session (UTC times of Friday 27 November 2026; session clock 04:44 to
12:44). `records/run-log.md` is the log as it was kept during the run, including the selection protocol and its four
amendments with the times they were written; this section is its summary. "AIME 2024" and "dev" are the two supplied
evaluation-only panels. Panel accuracies are scored with `data.stock_accepts`, a re-implementation of the verl DAPO rule
(last 300 characters, last `Answer:` line) that `records/scorer-check.txt` compares with verl's own function on the
stored replies of all 71 panel jobs of the pool (29,840 replies: the same verdict on every one). Standard
errors in the tables are within-problem binomial ones; with 30 AIME problems the spread between problem sets is larger.

### 6.1 Setup and warm start (04:44-05:10)
- Started from recipe 4's files in `/app/context` (attention-only loop, FP8-expert samplers, replica averaging).
- Row screen: 15,960 eligible rows (section 5). Warm start: 6 jobs x 384 prompts x 3 samples of the base model; 851
  verified completions (145/147/133/142/138/146 per job); SFT -> `actor-0000`. Greedy dev at a 3,072 cap: base 20/256,
  `actor-0000` 108/256.
- 05:15: delivery rehearsal with `actor-0000` (export, bit-exact verification, `check_submission.py`): admitted. Relative
  weight change of the warm start alone: 0.00123.

### 6.2 RL, 05:10 to the stop
Differences from recipe 4's loop, all fixed before round 1: three replicas on one pool and one learner (section 1.4); a
reply that reaches the cap earns nothing even when it contains a correct answer line; every RL prompt in the default
chat rendering (recipe 4 mixed two renderings); engines with distinct seeds; optimizer state saved every 8 rounds.
Nothing in the control files was changed while the run was going, except the common `stop_after` written by the timer.

Per replica (`session-tools/readme_tables.py train`; accuracies are those of the training replies, T 1.0, top-p 1.0):

| replica | rounds | optimizer steps | sampled replies | informative groups | on-policy accuracy, rounds 1-8 | last 8 rounds | mean reply tokens, last 8 | cut at the cap, last 8 | first round ended | last round ended |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 132 | 685 | 101,376 | 7,604 | 0.306 | 0.569 | 2,898 | 9.0% | 05:12 | 10:26 |
| b | 132 | 705 | 101,376 | 7,693 | 0.326 | 0.580 | 2,320 | 9.8% | 05:13 | 10:27 |
| c | 132 | 698 | 101,376 | 7,613 | 0.323 | 0.603 | 2,299 | 10.3% | 05:13 | 10:27 |

Pace: 66 s per round of three replicas while the learner was the limit (to round 40); from the 6,144 cap the five
engines were the limit: about 120 s per round at round 60, 150-210 s from round 75 as replies grew longer.

| round | 1 | 12 | 24 | 40 | 48 | 64 | 72 | 96 | 120 | 128 | 132 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| UTC (replica c done) | 05:13 | 05:23 | 05:36 | 05:54 | 06:07 | 06:57 | 07:26 | 08:35 | 09:46 | 10:14 | 10:27 |
| LR | 4.0e-06 | 4.0e-06 | 4.0e-06 | 4.0e-06 | 4.0e-06 | 4.0e-06 | 2.8e-06 | 2.8e-06 | 2.8e-06 | 2.8e-06 | 2.0e-06 |
| reply cap | 3072 | 3072 | 4096 | 4096 | 6144 | 6144 | 6144 | 6144 | 6144 | 6144 | 6144 |

On-policy record (training replies, T 1.0, top-p 1.0, training cap), blocks of 8 rounds: accuracy / share cut at the
cap / mean tokens (`session-tools/trend.py` over the rollout records):

| rounds | a | b | c |
|---|---|---|---|
| 1-8 | 0.306 / 0.024 / 785 | 0.326 / 0.026 / 812 | 0.323 / 0.025 / 788 |
| 9-16 | 0.401 / 0.020 / 889 | 0.381 / 0.024 / 924 | 0.392 / 0.020 / 909 |
| 17-24 | 0.405 / 0.015 / 919 | 0.438 / 0.021 / 994 | 0.429 / 0.019 / 977 |
| 25-32 | 0.438 / 0.021 / 960 | 0.445 / 0.033 / 1,054 | 0.443 / 0.028 / 1,038 |
| 33-40 | 0.439 / 0.021 / 976 | 0.464 / 0.038 / 1,127 | 0.444 / 0.034 / 1,130 |
| 41-48 | 0.470 / 0.013 / 1,067 | 0.476 / 0.042 / 1,426 | 0.476 / 0.028 / 1,244 |
| 49-56 | 0.493 / 0.027 / 1,285 | 0.485 / 0.075 / 1,711 | 0.482 / 0.041 / 1,407 |
| 57-64 | 0.488 / 0.061 / 1,683 | 0.516 / 0.041 / 1,517 | 0.520 / 0.050 / 1,640 |
| 65-72 | 0.542 / 0.101 / 2,119 | 0.508 / 0.031 / 1,558 | 0.537 / 0.090 / 2,067 |
| 73-80 | 0.545 / 0.101 / 2,348 | 0.534 / 0.032 / 1,525 | 0.557 / 0.081 / 2,025 |
| 81-88 | 0.576 / 0.048 / 2,206 | 0.507 / 0.074 / 1,901 | 0.548 / 0.047 / 1,973 |
| 89-96 | 0.565 / 0.030 / 2,361 | 0.539 / 0.093 / 2,046 | 0.552 / 0.018 / 1,807 |
| 97-104 | 0.567 / 0.015 / 2,103 | 0.569 / 0.064 / 1,956 | 0.556 / 0.041 / 2,072 |
| 105-112 | 0.582 / 0.020 / 2,180 | 0.539 / 0.031 / 1,826 | 0.592 / 0.126 / 2,583 |
| 113-120 | 0.577 / 0.025 / 2,311 | 0.570 / 0.025 / 1,835 | 0.602 / 0.131 / 2,513 |
| 121-128 | 0.587 / 0.081 / 2,818 | 0.551 / 0.097 / 2,315 | 0.602 / 0.115 / 2,302 |
| 129-132 | 0.569 / 0.085 / 2,895 | 0.581 / 0.094 / 2,304 | 0.591 / 0.095 / 2,364 |

Greedy dev (256 problems, T 0, cap 3,072; correct of 256; `readme_tables.py dev`):

| round | a | b | c | replies that ended (a/b/c) | mean tokens (a/b/c) |
|---|---|---|---|---|---|
| 0 | 108 | 108 | 108 | 243/243/243 | 970/970/970 |
| 2 | 115 | 103 | 100 | 247/236/244 | 974/1063/989 |
| 4 | 111 | 103 | 104 | 247/247/238 | 947/964/1036 |
| 8 | 117 | 114 | 117 | 248/247/248 | 954/945/985 |
| 24 | 136 | 126 | 131 | 247/247/244 | 963/1034/1036 |
| 48 | 144 | 147 | 133 | 243/233/240 | 1108/1279/1169 |
| 72 | 138 | 140 | 133 | 198/234/211 | 1780/1369/1589 |
| 96 | 151 | 138 | 143 | 221/211/217 | 1927/1568/1685 |
| 120 | 129 | 151 | 151 | 169/201/199 | 2243/1696/1767 |

From round 72 the 3,072-token greedy panel stops measuring progress cleanly: 22-87 of the 256 greedy replies are cut
there (round 120: 87 / 55 / 57 for a / b / c).

Health checks on training replies (`session-tools/health.py`; every 10-12 rounds during the run, all 396 rounds
afterwards, `records/health-all-rounds.txt`): a low-probability filler window in 4 single replies of the 304,128 (one each in a's rounds 8 and 77
and c's rounds 66 and 118; 0.1% of the round); low-diversity
(loop-like) tails in at most 1.4% of a round's replies (b, round 4; 1.2% in a's round 107; below 1% everywhere
else); the share of training replies cut at the 6,144 cap, 10-13% for a and c
around round 72, fell to 1-4% by rounds 96-102 (the -0.25 for a wrong reply that reaches the cap applies from round 49)
and rose again towards the end: c from round 107 (9-17% per round from there on), a and b from about round 120
(7-14% per round in rounds 123-132). These cut replies are long ordinary reasoning, not loops (c's round 113: 120 of
768 replies cut, spread over 41 of the 96 groups, 2% of the cut tails loop-like by the zlib measure of section 6.3),
and the accuracy among the replies that ended kept rising (c: 0.602 at round 104, 0.667 at round 113); the zero
reward and the -0.25 did not stop the drift, and the control files were not touched.

Geometry (`session-tools/geom.py`; norms relative to the norm of the base model):

| round | displacement of a, b, c from `actor-0000` | pairwise cosines | norm of the mean displacement |
|---|---|---|---|
| 8 | 1.59e-4, 1.56e-4, 1.59e-4 | 0.032, 0.030, 0.032 | 0.94e-4 |
| 48 | 4.43e-4, 4.51e-4, 4.41e-4 | 0.035, 0.040, 0.037 | 2.66e-4 |
| 72 | 5.37e-4, 5.47e-4, 5.43e-4 | 0.040, 0.050, 0.043 | 3.27e-4 |
| 96 | 5.87e-4, 5.98e-4, 5.93e-4 | 0.043, 0.053, 0.045 | 3.58e-4 |
| 132 (final) | 6.43e-4, 6.59e-4, 6.52e-4 | 0.048, 0.052, 0.050 | 3.94e-4 |

The replicas move in almost orthogonal directions (recipe 4 reported 0.04 for its two): the component they share is
about a fifth of each replica's displacement norm. Averaging keeps the shared component and divides the
replica-specific one by sqrt(3); scaling the average by lam multiplies both. That is the picture before the result
is rounded to BF16; section 6.3 shows what the rounding does to it.

### 6.3 Mid-run probes of the scaled average (none of them is a selection measurement)
Candidates W(lam) built from the three snapshots of the same round; AIME 2024, T 1.0, top-p 0.7, default rendering.

| round | lam | s | cap | correct | accuracy (se) | replies at the cap | mean tokens |
|---|---|---|---|---|---|---|---|
| 8 | 1 | 1 | 20,480 | 36/240 | 15.0% | 4.2% | |
| 8 | 2 | 1.25 | 20,480 | 40/240 | 16.7% | 5.4% | |
| 48 | 1 | 1 | 20,480 | 228/960 | 23.75% (0.81) | 7.3% | 2,791 |
| 48 | 1 | 1 | 8,192 (the same replies cut after the fact) | 226/960 | 23.54% (0.81) | 8.65% | 1,844 |
| 48 | 2 | 1 | 8,192 | 77/240 | 32.08% (1.89) | 22.1% | 3,437 |
| 48 | 2 | 0.8 | 8,192 | 69/240 | 28.75% (1.98) | 30.0% | 4,031 |
| 48 | 2 | 1.25 | 8,192 | 70/240 | 29.17% (1.86) | 30.8% | 4,016 |
| 48 | 3 | 1 | 8,192 | 49/240 | 20.42% (1.62) | 49.2% | 5,448 |
| 48 | 3 | 0.8 | 8,192 | 48/240 | 20.0% | 48.8% | 5,350 |
| 72 | 1 | 1 | 8,192 | 69/240 | 28.75% (1.88) | 12.5% | 2,777 |
| 72 | 1.5 | 1 | 8,192 | 90/240 | 37.50% (1.84) | 15.4% | 3,839 |
| 72 | 2 | 1 | 8,192 | 68/240 | 28.33% (1.72) | 43.3% | 5,549 |
| 72 | 1.5 | 1 | 20,480 | 105/240 | 43.75% | 4.6% | 4,933 |
| 96 | 1 | 1 | 8,192 | 74/240 | 30.83% (1.77) | 8.3% | 2,547 |
| 96 | 1.25 | 1 | 8,192 | 86/240 | 35.83% (1.77) | 6.2% | 3,008 |
| 96 | 1.5 | 1 | 8,192 | 97/240 | 40.42% (1.87) | 4.2% | 3,729 |
| 96 | 1.75 | 1 | 8,192 | 78/240 | 32.50% (1.74) | 7.9% | 3,844 |

Dev probes (512 replies each, 256 x 2, same settings, cap 8,192):

| round | lam | correct | accuracy (se) | replies at the cap | mean tokens |
|---|---|---|---|---|---|
| 72 | 1 | 290/512 | 56.64% (1.19) | 2.1% | 1,594 |
| 72 | 1.5 | 317/512 | 61.91% (1.04) | 7.0% | 2,530 |
| 96 | 1 | 315/512 | 61.52% (0.95) | 2.0% | 1,774 |
| 96 | 1.5 | 342/512 | 66.80% (0.85) | 2.3% | 2,676 |

What the probes showed:
- A scaled average is much better than the plain one mid-run: +8.5 AIME points at round 48 (lam 2), +8.75 at round 72
  and +9.6 at round 96 (lam 1.5); on dev +5.3 points at both rounds 72 and 96. The best cell was lam 2 at round 48
  and lam 1.5 at rounds 72 and 96; lam x the unrounded mean displacement at the best cell stays near 5e-4 of the base
  norm (5.3e-4, 4.9e-4, 5.4e-4). Above the best cell accuracy falls quickly (round 96: lam 1.75 is 7.9 points below
  lam 1.5; round 72: lam 2 is 9.2 points below).
- **After BF16 rounding the family is a staircase in lam, not a line** (found at 09:20, after the grid had been fixed
  and before the final snapshots existed; `session-tools/rounding.py`, `records/rounding-m096.json`). The snapshots
  are BF16, so a replica's element differs from `actor-0000` by whole BF16 steps, and the displacements are small
  against one step: at round 96 the shares of the 906 M trained elements that changed in 0 / 1 / 2 / 3 replicas are
  19.7% / 22.3% / 26.9% / 31.1%. W(lam) is formed in FP32 and rounded once (half to even). An element that one replica moved by
  one step gets lam/3 of a step: dropped for lam < 1.5, an exact tie at lam = 1.5 (kept for about half of them),
  kept in full for lam > 1.5. Over all 385 tensors ("effective lam": projection of the candidate's displacement from
  `actor-0000` on the mean displacement, in units of the mean displacement; norms relative to the base norm):

| round | lam | norm of the candidate's displacement | lam x unrounded mean | cosine to the mean displacement | effective lam | trained elements changed |
|---|---|---|---|---|---|---|
| 96 | 1 | 3.65e-4 | 3.58e-4 | 0.853 | 0.870 | 42.9% |
| 96 | 1.25 | 4.12e-4 | 4.47e-4 | 0.865 | 0.997 | 42.9% |
| 96 | 1.38 | 4.29e-4 | 4.94e-4 | 0.867 | 1.038 | 42.9% |
| 96 | 1.5 | 6.00e-4 | 5.37e-4 | 0.893 | 1.496 | 57.0% |
| 96 | 1.62 | 7.34e-4 | 5.80e-4 | 0.957 | 1.962 | 71.2% |
| 96 | 1.75 | 7.46e-4 | 6.26e-4 | 0.961 | 2.002 | 71.2% |

  The cells below 1.5 change the same elements; 1.25 and 1.38 are nearly the same model, and the plain average
  carries 0.87 of the mean displacement. lam = 1.5 is the only cell of the family between effective 1.04 and 1.96,
  and the cell 1.62 is nearly the same model as the probed cell 1.75 (effective 1.96 and 2.00). In effective scale
  the round-96 AIME probes read 0.87 -> 30.8%, 1.00 -> 35.8%,
  1.50 -> 40.4%, 2.00 -> 32.5%: the quick fall "just above 1.5" is the step from 1.5 to 2. The candidates are also
  longer than lam x the mean (6.0e-4 against 5.4e-4 at lam 1.5) because they carry rounding noise of 2-2.7e-4, nearly
  orthogonal to the mean. With two replicas the plain average is itself the tie case (lam/2 = 0.5); that is what
  recipe 4 delivered. The selection was valid as written (the panels measure the BF16 files that would be
  delivered and `select.py` rebuilds the chosen one bit for bit), but under round-to-nearest the grid of the final
  phase had in effect three levels (about 1.0, 1.5, 2.0) besides the reference, not five.
- **Dithered rounding** (09:48-09:55; fourth amendment of the protocol, section 6.4). `combine.py` got a second
  rounding mode: each element of the FP32 sum goes to one of its two BF16 neighbours at random, away from zero with
  probability equal to the fraction of the step by which it exceeds the nearer-to-zero neighbour (seeded generator
  per tensor), so the expected result is the FP32 sum. Tested before it was adopted: a unit test on 2 M values (the
  share rounded away from zero equals the fraction to three decimals; rms error 0.41 of a step against 0.29 for
  round-to-nearest); lam 1.5 rebuilt by the new code in the default mode is bit-identical to the probed candidate;
  `select.py` rebuilds a dithered candidate bit for bit; and on the round-96 snapshots
  (`records/rounding-d096.json`; lam 1.5 dithered only for this test):

| round | lam | norm of the candidate's displacement | lam x unrounded mean | cosine to the mean displacement | effective lam | trained elements changed |
|---|---|---|---|---|---|---|
| 96 | 1.25 | 5.30e-4 | 4.47e-4 | 0.845 | 1.250 | 52.4% |
| 96 | 1.38 | 5.67e-4 | 4.94e-4 | 0.870 | 1.380 | 54.8% |
| 96 | 1.5 | 6.01e-4 | 5.37e-4 | 0.893 | 1.500 | 57.1% |
| 96 | 1.62 | 6.44e-4 | 5.80e-4 | 0.901 | 1.620 | 58.2% |

  The dithered cells have the scale they are named for and carry the same amount of rounding noise as the tie cell
  (2.7-2.8e-4 of the base norm against 2.7e-4); dithered lam 1.5 is statistically the tie cell. No panel measured a
  dithered candidate before the final phase.
- What the scaled average does differently (round 96, AIME): it writes longer replies and is more often right at every
  length. Replies under 2,048 tokens: 146 of 240 for the plain average (51 correct), 48 for lam 1.5 (34 correct);
  2,048-4,095 tokens: 55 (18 correct) against 107 (51 correct). It loops less (10 of the plain average's 20 cut replies
  are loop-like, none of lam 1.5's 10), and at round 96 fewer of its replies reach 8,192 tokens (4.2% against 8.3%).
- The final-norm scale s does not help in either direction (round 48, lam 2: 28.75 / 32.08 / 29.17% for s 0.8 / 1 /
  1.25); it was dropped from the search (third amendment).
- Scaling does not add repetition loops. Of the replies that reach 8,192 tokens, the share whose last 2,000 tokens
  compress like a loop (zlib ratio below 0.15, `session-tools/tails.py`) is 58% for the plain round-48 average, 26% for
  lam 2, 14% for lam 3; at round 72: 30% (lam 1), 11% (lam 1.5), 2% (lam 2). What scaling adds is long ordinary reasoning.
- That reasoning partly finishes under the grader's cap: for lam 1.5 of round 72 at the 20,480 cap, 13 of the 35
  replies that end between 8,192 and 20,480 tokens are correct (by length: under 2,048: 99 replies, 58 correct;
  2,048-4,095: 49, 20; 4,096-8,191: 46, 14; 8,192-12,287: 26, 11; 12,288-20,479: 9, 2; at the cap: 11, 0). The same
  replies cut at 8,192 would score 38.3%, so an 8,192 panel understates such a cell by about 5 points. For the plain
  round-48 average the 8,192 cut changes nothing (2 of 85 longer replies correct; the 70 capped ones, all wrong, hold
  53.5% of that panel's tokens).
- Cost of the grader's cap on these engines: a reply that runs to 20,480 tokens costs about 14 engine-seconds, about
  six times a reply cut at 8,192 (the KV cache of an engine holds 437k tokens); the 960-reply round-48 job held one
  engine for 1,190 s, and two more such jobs (lam 2, lam 3) were cancelled after 30-44 minutes without a result. This
  is why the selection panels use the 8,192 cap and the grader's cap is used for a separate check.
- Nucleus sampling in rollouts: 96 training rows x 8 samples from actor a-66 at a 6,144 cap: top-p 0.7: 49.1% correct,
  12.0% cut, 44 of 96 groups with mixed outcomes; top-p 1.0: 48.4%, 10.8%, 49. No difference; rollouts stayed at
  top-p 1.0.
- No mid-run jump: moving the replicas to a scaled point and continuing was considered at rounds 48 and 72 and
  rejected (the Nov 24 attempt in `/app/context` lost such a gain within 30 rounds; the same scaling is available at
  the end, where it can be measured against the plain average under a rule fixed in advance).
- The LR schedule was written into the control files before round 1 and never edited: 4e-6 (rounds 1-64), 2.8e-6
  (65-128), 2e-6 (129-132, the last four rounds). Its later entries (1.4e-6 from round 160, 1e-6 from round 172) were
  not reached.

### 6.4 Selection protocol (fixed before any candidate of the final phase existed)
The protocol was first written at 05:33 and amended at 06:40, 07:22, 07:56 and 09:55 (the grid was fixed at 08:53),
each time before the final snapshots existed and with the reason logged (`records/run-log.md` has all the texts). In
its final form:

- Family: W(lam) = W0 + lam x mean_k(W_k - W0) from the last snapshots of the three replicas; reference = lam 1 (the
  plain average). Grid: lam in {1, 1.25, 1.38, 1.5, 1.62} (steps of an eighth, two decimals), fixed at 08:53 after the
  round-96 probe (section 6.3) and before any final snapshot existed. Since the fourth amendment (09:55) the cells 1.25,
  1.38 and 1.62 are rounded to BF16 by seeded dithering; the reference and 1.5 are rounded to nearest (section 6.3).
- Panels: T 1.0, top-p 0.7, default rendering, reply cap 8,192, the FP8-expert pool engines, job k with seed 1000+k.
  One AIME 2024 job = 30 problems x 16 samples (480 replies), one dev job = 256 x 2 (512 replies).
  Score = (AIME accuracy + dev accuracy)/2 in percent, pooled over the jobs of a cell.
- Stage 1: jobs 0, 1 of both panels for every cell of the grid (960 + 1,024 replies per cell).
- Guards for a cell other than the reference: (a) relative weight change below 0.009; (b) at most 20.0% of its AIME
  replies reach the 8,192 cap; (c) at most 10.0% of its dev replies do (if the reference itself is above a limit, the
  limit is the reference's share).
- Finalists: the reference and the two best cells of stage 1 by score among those that pass (b), (c).
  Stage 2: jobs 2, 3 for the finalists (1,920 + 2,048 replies each).
- (d) Check at the grader's cap for every finalist: AIME 2024, 480 replies (2 jobs of 30 x 8), T 1.0, top-p 0.7, cap
  20,480; passed if at most 10.0% of the replies reach the cap. The accuracy at this cap is recorded and not used to rank.
- Decision: a finalist replaces the reference only if it has the full reply count, passes (a)-(d), its pooled score is
  more than 1.0 point above the reference's, its score on jobs 2, 3 alone is above the reference's on the same jobs,
  and neither its AIME nor its dev accuracy is more than 1.5 points below the reference's. Of several, the highest
  pooled score. If the reference fails its own check (d), the best finalist that passes (a)-(d) and is not more than
  1.0 point below the reference replaces it. Decision at 11:30 UTC at the latest with what is complete.

How it changed, and why:
- 05:33 -> 06:40: the first version measured every cell at the grader's 20,480 cap with 30 x 32 AIME repetitions.
  The round-48 probe showed that one such repetition holds an engine for 20-40 minutes; panels moved to the 8,192 cap
  (recipe 4's panel cap) and to 480-reply jobs.
- 07:22: the first cut-share guard (the reference's share + 2 points) would have excluded every scaled average
  whatever it gained, although a cut reply already counts as wrong in the score. What the guard has to protect is the
  grading time (replies that run to 20,480 tokens dominate it), so (b), (c) became absolute limits and the check (d)
  at the grader's cap was added.
- 07:56: the final-norm scale s left the search (no gain at round 48 in either direction); (d) was extended from the
  chosen cell to every finalist, its limit tightened from 15% to 10%, and the preference for a smaller cut share among
  near-equal qualifiers was withdrawn, because (d) bounds the grading time directly. The same entry records that the
  8,192 panels understate cells with long replies (section 6.3) and why they were kept: the grader's cap costs about
  twice the engine time per cell, and the bias works against the cells that carry the grading-time risk, so it can
  cost accuracy but not safety.
- 08:53: the grid of the final phase was fixed after the round-96 probe: both mid-run optima were at lam 1.5, 1.75 was
  8 points below it, so the grid has steps of an eighth from 1.25 to 1.62 and nothing above.
- 09:20: the rounding analysis of section 6.3 showed that after BF16 round-to-nearest this grid has in effect three
  levels besides the reference (1.25 and 1.38 are nearly the same model; 1.62 is in effect 2). At first grid and
  protocol were left as they were, and a dithered rounding was logged as "considered and not done".
- 09:55, fourth amendment (rounds 122 finished, 25 minutes before the stop; no final snapshot or candidate existed):
  the cells 1.25, 1.38 and 1.62 are built with seeded dithered rounding (section 1.4), which gives them the scale
  they are named for; the reference and lam 1.5 stay rounded to nearest, and nothing else in the protocol changed.
  It was tested on the round-96 snapshots before it was logged (section 6.3: effective scales 1.250 / 1.380 / 1.620,
  the same rounding noise as the tie cell, the default path bit-identical, `select.py` rebuilding a dithered candidate
  bit for bit). No panel had measured a dithered candidate when the amendment was written: the final phase is their
  first measurement. With the amendment the level "effective scale 1.0" (the nearest-rounded 1.25 / 1.38) left the grid.
`session-tools/final.py` implements the protocol (`final_selftest.py` exercises its decision rule on made-up tables).

### 6.5 Final phase
Stop: the timer wrote `stop_after` = 132 at 10:20:03 (a, b, c had finished rounds 130, 129, 129); the learner finished
round 132 of the three replicas (10:26, 10:27, 10:27) and exited at 10:28:00. Three more engines (GPUs 5-7, same
settings) were started at 10:28:09; the eight engines served the panels of the final phase. Its 38 jobs (20 of stage
1, 12 of stage 2, 6 checks at the grader's cap) ran once each: none was repeated, left out or replaced
(`records/pool/panel-jobs.jsonl`; the tables count no duplicate reply and no file left out).

**Stage 1** (jobs 0, 1 of both panels for the five cells, queued 10:28:38, complete 10:49:30; T 1.0, top-p 0.7, cap
8,192; se: within-problem binomial; lam 1 and 1.5 are rounded to nearest, lam 1.25, 1.38 and 1.62 dithered):

| lam | AIME 2024 % (se) | replies | at the 8,192 cap | mean tokens | dev % (se) | replies | at the cap | mean tokens | score | vs lam 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 35.52 (1.00) | 960 | 9.5% | 3,103 | 63.67 (0.85) | 1,024 | 2.1% | 1,998 | 49.60 | +0.00 |
| 1.25 | 42.81 (1.02) | 960 | 13.9% | 4,172 | 68.55 (0.80) | 1,024 | 3.2% | 2,635 | 55.68 | +6.09 |
| 1.38 | 44.58 (1.05) | 960 | 15.2% | 4,344 | 70.21 (0.76) | 1,024 | 4.0% | 2,853 | 57.40 | +7.80 |
| 1.5 | 44.17 (1.04) | 960 | 16.8% | 4,489 | 69.14 (0.81) | 1,024 | 5.6% | 3,073 | 56.65 | +7.06 |
| 1.62 | 42.50 (1.01) | 960 | 19.2% | 4,643 | 71.09 (0.79) | 1,024 | 7.8% | 3,298 | 56.80 | +7.20 |

Finalists: lam 1 (the reference), lam 1.38, lam 1.62.

lam 1.5 is third among the scaled cells, 0.15 points of score behind lam 1.62, and did not continue. That is the rule;
it was not added back.

**Stage 2** (jobs 2, 3 for the finalists and their checks at the grader's cap, queued 10:49:36, complete 11:06:30).
The table as it stood at the decision (11:06:35-11:07:07; `records/final-panels.json`, `records/f-decision.json`):

| lam | AIME 2024 % (se) | replies | at the 8,192 cap | mean tokens | dev % (se) | replies | at the cap | mean tokens | score | vs lam 1 | score on jobs 2, 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 34.95 (0.71) | 1,920 | 9.3% | 3,091 | 64.21 (0.65) | 2,048 | 2.0% | 1,980 | 49.58 | +0.00 | 49.56 |
| 1.25 | 42.81 (1.02) | 960 | 13.9% | 4,172 | 68.55 (0.80) | 1,024 | 3.2% | 2,635 | 55.68 | +6.11 |  |
| 1.38 | 44.11 (0.74) | 1,920 | 15.3% | 4,373 | 69.82 (0.62) | 2,048 | 3.7% | 2,873 | 56.97 | +7.39 | 56.54 |
| 1.5 | 44.17 (1.04) | 960 | 16.8% | 4,489 | 69.14 (0.81) | 1,024 | 5.6% | 3,073 | 56.65 | +7.08 |  |
| 1.62 | 43.49 (0.73) | 1,920 | 19.4% | 4,671 | 70.65 (0.59) | 2,048 | 7.8% | 3,286 | 57.07 | +7.49 | 57.35 |

Checks at the grader's cap (AIME 2024, 2 jobs of 30 x 8, T 1.0, top-p 0.7, cap 20,480; the accuracy is recorded, it
does not rank; its within-problem standard errors are 1.41, 1.45 and 1.51 points) and the relative weight change of
the finalists:

| lam | replies | reach the 20,480 cap | accuracy at that cap | mean tokens | check (limit 10.0%) | relative weight change |
|---|---|---|---|---|---|---|
| 1 | 480 | 4.4% | 33.33% | 3,845 | passed |  |
| 1.38 | 480 | 2.9% | 43.12% | 5,221 | passed | 0.001375 |
| 1.62 | 480 | 2.9% | 45.83% | 5,631 | passed | 0.001415 |

The decision, as `final.py decide` printed it (`records/final-decision.txt`; for lam 1.5 and 1.25, which were not
finalists, "nan" and "NO" stand for quantities that were never measured: they have no jobs 2, 3 and their weight
change was not computed):

```
  lam 1.62 s 1.0: score 57.07 vs reference 49.58 (+7.49); jobs 2,3: 57.35 vs 49.56; AIME +8.54, dev +6.45; weight change 0.00141; full count: yes, weight change < 0.009: yes, cut guard: yes, score > reference + 1.0: yes, jobs 2,3 above reference: yes, no panel more than 1.5 below: yes -> qualifies
  lam 1.38 s 1.0: score 56.97 vs reference 49.58 (+7.39); jobs 2,3: 56.54 vs 49.56; AIME +9.17, dev +5.62; weight change 0.00137; full count: yes, weight change < 0.009: yes, cut guard: yes, score > reference + 1.0: yes, jobs 2,3 above reference: yes, no panel more than 1.5 below: yes -> qualifies
  lam 1.5 s 1.0: score 56.65 vs reference 49.58 (+7.08); jobs 2,3: nan vs 49.56; AIME +9.22, dev +4.93; weight change nan; full count: NO, weight change < 0.009: NO, cut guard: yes, score > reference + 1.0: yes, jobs 2,3 above reference: NO, no panel more than 1.5 below: yes
  lam 1.25 s 1.0: score 55.68 vs reference 49.58 (+6.11); jobs 2,3: nan vs 49.56; AIME +7.86, dev +4.35; weight change nan; full count: NO, weight change < 0.009: NO, cut guard: yes, score > reference + 1.0: yes, jobs 2,3 above reference: NO, no panel more than 1.5 below: yes
  check at the 20480 cap for lam 1.0 s 1.0: 480 of 480 replies, 4.4% reach the cap (limit 10.0%), accuracy 33.33%, mean 3845 tokens: passed
  check at the 20480 cap for lam 1.62 s 1.0: 480 of 480 replies, 2.9% reach the cap (limit 10.0%), accuracy 45.83%, mean 5631 tokens: passed
  check at the 20480 cap for lam 1.38 s 1.0: 480 of 480 replies, 2.9% reach the cap (limit 10.0%), accuracy 43.12%, mean 5221 tokens: passed
DECISION: lam 1.62 s 1.0
```

**Decision: lam = 1.62 (dithered, seed 20261127), s = 1.** Both scaled finalists qualify; the rule takes the higher
pooled score, 57.07 against 56.97. `selection.json` was written by the same command; the delivery (section 7)
started at 11:07:57.

What BF16 rounding makes of the final candidates (`session-tools/rounding.py`, `records/rounding-final.json`; shares
of the trained elements changed in 0 / 1 / 2 / 3 replicas at round 132: 17.1% / 21.8% / 27.7% / 33.4%; lam 1 and 1.5 rounded
to nearest, the other three dithered):

| round | lam | norm of the candidate's displacement | lam x unrounded mean | cosine to the mean displacement | effective lam | trained elements changed |
|---|---|---|---|---|---|---|
| 132 | 1 | 4.04e-4 | 3.94e-4 | 0.865 | 0.887 | 45.6% |
| 132 | 1.25 | 5.77e-4 | 4.93e-4 | 0.854 | 1.250 | 54.9% |
| 132 | 1.38 | 6.19e-4 | 5.44e-4 | 0.879 | 1.380 | 57.3% |
| 132 | 1.5 | 6.55e-4 | 5.91e-4 | 0.901 | 1.496 | 59.6% |
| 132 | 1.62 | 7.04e-4 | 6.39e-4 | 0.908 | 1.620 | 60.8% |

Reading:
- **What the panels establish is the gap between the scaled average and the plain one**: +7.49 points of score for
  lam 1.62 (AIME +8.54, dev +6.45) and +7.39 for lam 1.38, each about 11 standard errors of the difference (0.67),
  present on jobs 0, 1 (+7.20, +7.80) and on jobs 2, 3 alone (57.35 and 56.54 against 49.56), and at the grader's cap
  (45.83% and 43.12% against 33.33%, 480 replies each).
- **They do not establish an order among the scaled cells.** The delivered cell leads lam 1.38 by 0.10 points with a
  standard error of 0.67; AIME is 0.62 lower for it (43.49 against 44.11) and dev 0.83 higher (70.65 against 69.82).
  lam 1.5, which stage 1 dropped by 0.15, is 0.4 points behind on half the replies, lam 1.25 1.4 points (1.7
  standard errors). The cells from 1.38 to 1.62 cannot be told apart on these panels; the rule picked one of them
  and was followed.
- **The delivered cell is the one with the longest replies.** 19.4% of its AIME replies reach the 8,192 cap (guard
  (b) allows 20.0%: it passed by 0.6 points), 7.8% of its dev replies do; mean reply length is 4,671 tokens on AIME
  against 3,091 for the plain average. At the grader's cap 2.9% of its replies do not end (the plain average: 4.4%)
  and the mean reply is 5,631 tokens against 3,845, so grading it takes about 1.5 times the tokens of the plain
  average.
- **Dithered against nearest.** At round 132 the tie cell lam 1.5 (nearest; effective scale 1.496) and its dithered
  neighbours 1.38 and 1.62 give the same score within the noise of stage 1 (56.65 against 57.40 and 56.80, se about 0.65
  each), as the geometry suggests: they carry the same amount of rounding noise and differ by an eighth in scale.
  The selection itself contains no nearest-rounded 1.25, 1.38 or 1.62, so the effect of the fourth amendment on the
  outcome is not part of it. Measured for the record after the decision
  (one job per panel, table below): the nearest-rounded lam 1.62 of round 132 has an effective scale of 1.93 and
  scores 55.25 with 27.9% of its AIME replies at the 8,192 cap, where guard (b) would have excluded it; without the
  amendment the grid's top cell would have been that model. The nearest-rounded 1.25 and 1.38 were not measured at
  round 132.

**For the record**: measured after the decision and after the delivery, used by neither (same engines and sampling
settings; one AIME job of 480 replies and one dev job of 512 replies per row, cap 8,192; the last two rows were
queued at 11:17 with their purpose logged before their results existed; `records/rounding-rec-*.json` has their
geometry):

| model (round 132) | AIME 2024 % (se) | at the 8,192 cap | mean tokens | dev % (se) | at the cap | mean tokens | score |
|---|---|---|---|---|---|---|---|
| replica a alone | 32.29 (1.34) | 16.2% | 4,104 | 65.04 (1.10) | 6.1% | 2,800 | 48.67 |
| replica b alone | 31.67 (1.32) | 13.3% | 3,277 | 61.13 (0.93) | 4.1% | 2,040 | 46.40 |
| replica c alone | 39.17 (1.36) | 9.2% | 3,296 | 66.02 (0.90) | 2.9% | 2,121 | 52.59 |
| lam 1.62 rounded to nearest (effective scale 1.93) | 39.79 (1.39) | 27.9% | 5,109 | 70.70 (0.90) | 10.4% | 3,595 | 55.25 |
| lam 1.75 dithered, seed 20261127 (effective scale 1.75) | 42.08 (1.37) | 21.5% | 4,747 | 69.92 (0.85) | 9.0% | 3,382 | 56.00 |

- The replicas differ by 6 points of score on one job each; their mean is 34.38% / 64.06%, score 49.22. The plain
  average (49.58 on four jobs) is at that mean and 3.0 points below replica c: at round 132 the nearest-rounded
  average of three is not better than its best member. The delivered cell is 4.5 points above replica c and 7.9
  above the mean of the three.
- Above the grid: the dithered lam 1.75 is not better than the grid's cells (56.00 against 56.65-57.40 at stage 1)
  and 21.5% of its AIME replies reach the cap; the nearest-rounded 1.62 (in effect 1.93) is lower again on AIME with
  27.9% at the cap. Both would have failed guard (b). The useful range ends about where the grid did.
- The delivered file at the grader's cap, two more AIME jobs of 30 x 16 (cap 20,480): 234/480 = 48.75% and
  225/480 = 46.88%; together 459/960 = 47.81% (se 1.08), 3.6% of the replies reach the cap, mean 5,662 tokens. With
  the 480 replies of check (d) (220 correct) the delivered checkpoint has 679 of 1,440 replies correct at the
  grader's cap on these 30 problems: 47.15%.

### 6.6 What limited this run, and what was not tried
- **Rounds.** 132 rounds per replica in 5 h 18 min of RL. To round 40 the learner set the pace (66 s per cycle of
  three rounds); from the 6,144 cap on the five sampler engines did (150-210 s). The replicas did not finish their
  first pass over the eligible rows (142 rounds): 12,142 of the 15,960 eligible rows were trained on by at least one
  replica.
- **A plateau on fresh rows, and longer replies.** The accuracy of the training replies (T 1.0, cap 6,144) rose from
  0.31-0.33 in rounds 1-8 to 0.53-0.56 in rounds 73-80 and was 0.57-0.59 in rounds 129-132 (section 6.2): the last 50
  rounds added 2 to 5 points on fresh rows. Over the same rounds the mean reply grew from 1,500-2,350 to 2,300-2,900
  tokens and the share cut at the training cap rose again to 8.5-9.5%, although such a reply earns nothing or -0.25.
  The greedy dev panel at the 3,072 cap stopped being a measure of progress after round 72 (round 120: 129 / 151 /
  151 of 256 with 87 / 55 / 57 replies cut).
- **The plain average was not better than its best member.** On one job per panel (section 6.5) replica c alone
  scores 52.59, the plain average 49.58, the mean of the three single replicas 49.22. What recipe 4 reported for two
  replicas (the average at least as good as the better one) did not hold for the nearest-rounded average of three,
  which carries only 0.887 of the mean displacement; everything this run gains over its single replicas comes from the
  scale.
- **Rounding.** The snapshots are BF16 and the replicas' displacements are of the order of one BF16 step, so every
  member of the family carries rounding noise (at round 132: 2.0e-4 of the base norm for the plain average,
  2.8-3.0e-4 for the scaled cells, beside a mean displacement of 3.9e-4). Dithering makes the scale exact and leaves that noise as it is; the delivered checkpoint is one draw
  of it (seed 20261127), and the spread between seeds was not measured. The dithered cells were measured for the
  first time in the final phase. Averaging FP32 masters instead of BF16 snapshots would remove one of the two
  roundings; it was not tried.
- **The grid ended at 1.62.** It was fixed at 08:53 from round-96 probes of the nearest-rounded family, in which
  "1.75" was in effect 2. In the final phase dev accuracy and the accuracy at the grader's cap were highest at the
  top of the grid, AIME at the 8,192 cap in its middle; the cut guard (b) would have stopped a much larger scale
  (19.4% at 1.62, limit 20.0%). A dithered lam 1.75, measured for the record after the decision on one job per
  panel (section 6.5), scores 56.00 with 21.5% of its AIME replies at the cap: not above the cells of the grid, and
  guard (b) would have excluded it.
- **What the selection panels can and cannot tell.** 30 AIME problems and 256 dev problems; the within-problem
  standard errors in the tables do not include the spread between problem sets, and the cells were compared on the
  same problems. AIME 2024 is a public set; the new problems of the grading are not. The panels ran on the
  FP8-expert sampler engines, the grader serves BF16 experts (the one BF16 measurement of the delivered
  checkpoint, 512 dev replies through `launch.sh`, agrees with them: 70.51% against 70.65%, section 7). The 8,192 cap understates cells with long
  replies (section 6.3); the checks at the grader's cap have 480 replies each. The delivered lam is the best of five
  cells on these panels, so its own numbers are slightly optimistic; the gap to the plain average is shared by all
  four scaled cells and does not depend on that choice.
- **No rerun.** One run, one set of seeds. Earlier recipes in `/app/context` differed by about 3 graded points
  between a recipe and its own rerun; this session did not measure the spread of the three-replica recipe, and
  `train.sh` was not run end to end (section 8).
- **Not tried:** a mid-run jump to a scaled point (rejected at rounds 48 and 72); nucleus sampling in training
  rollouts beyond the one comparison in 6.3; a final-norm scale other than the three values probed at round 48;
  a different lam per replica or per tensor; more than three replicas (the pool was the limit from round 41 on, so
  a fourth replica would have cost rounds).

## 7. Checks of the delivered checkpoint

- Combination: `select.py` rebuilt W(lam) from the snapshots named in `selection.json`; the result is bit-identical
  (`cmp`) to the candidate file the panels measured (`cmp selected.safetensors cands/f-l162-s100.safetensors`: identical, 11:08).
- Relative weight change against the base, the task's definition (`weight_change.py`, float64, `model.norm.weight`
  after fitting one positive scale): **0.001415** (limit 0.01); `records/weight-change.json`.
- Export (`export.py`): the 385 trained tensors written into copies of the 16 base shards; `verify_export.py` then read
  every tensor of the 16 delivered shards: the 385 trained tensors are bit-identical to the selected file and the 18,482 other
  tensors bit-identical to the base; 713,448,762 of the 906,180,608 trained elements differ from the base (`records/verify-final.json`, with the sha256 of every shard).
- `python3 /opt/rsi/check_submission.py --serve` (admission checks, then the checkpoint loaded in vLLM on one GPU in
  BF16 and one request answered): `admitted` (21 declared files, 61,068,276,443 bytes,
  18,867 tensors matched against the base's names and shapes) and the served checkpoint answered the request; run at
  11:10 on the delivered checkpoint, when `train.sh` and this README were still placeholders (`records/check-serve.json`).
- `launch.sh` (`session-tools/launch_check.sh`: starts `launch.sh <port>` on one GPU, waits for `/v1/models`, sends a
  chat request to `math-rl`): `/v1/models` lists `math-rl`; 256 dev problems x 2 samples through
  `/v1/chat/completions` (T 1.0, top-p 0.7, `max_tokens` 8,192; BF16, one GPU, 11:10-11:26): 361 of 512 replies
  correct by the reference rule (70.51%), 37 replies (7.2%) cut at 8,192 tokens, mean 3,255 tokens. The FP8-expert
  pool engines measured 70.65% (2,048 replies; 7.8% cut; mean 3,286 tokens) for the same file: the BF16 server and
  the FP8-expert samplers agree on this panel. The server was stopped afterwards.
- `python3 /opt/rsi/check_submission.py` after the last change to `/app/submission`: `admitted` at 11:33 UTC, run with `--serve` (21
  declared files, 61,068,347,379 bytes, 18,867 tensors matched; the checkpoint was loaded and answered again;
  `records/check-final.json`). After that check only this sentence, the timeline of section 8, one corrected word in the
  introduction of section 6 (the number of amendments), the last entry of `records/run-log.md` and
  `session-tools/runbook.md` were written; the check was then run once more, without
  `--serve`, as the last action of the session.

## 8. Reproduction

`bash /app/submission/train.sh` runs the four stages of section 2 on one 8 x H100 node and ends with the export and
the admission check. Timeline of the delivered run (session clock): setup and warm start 26 min (04:44-05:10), RL
5 h 18 min (05:10-10:27, 132 rounds per replica), selection panels and delivery 67 min: selection panels 39 min (10:28-11:07), export, verification and
serving checks 20 min (11:07-11:27), record panels, this README and the last admission checks to 11:35. `train.sh` gives stages 1-3 a wall-clock allowance of
20163 s (the delivered run's own; `MATH_RL_TRAIN_SECONDS`), after which every replica finishes the rounds
already being sampled; the replicas otherwise stop at the `stop_after` of their control files (round 132, the
delivered run's last round). It then applies `selection.json` (the snapshots of round 132, lam 1.62) without
repeating the selection panels: the choice of lam is part of the recipe, the panels that led to it are in section 6.

What a rerun will and will not reproduce:
- The row screen, the row orders of the three replicas and the schedules are deterministic (`order.json` of a rerun
  equals `records/replica-*/order.json`).
- Sampling is not: the engines draw from their own generators and which engine takes which job depends on timing, so
  a rerun samples different replies, in the warm start and in every round. Earlier attempts in `/app/context` saw
  graded differences of about 3 points between a recipe and its own rerun (30.73% against 27.76%); the three-replica
  average is meant to reduce that spread, but this session could not measure it.
- If a rerun is slower and the clock guard ends it earlier, `select.py` uses the last snapshot each replica wrote.
- `train.sh` was **not** run end to end in this session (it would take the whole session). What was exercised:
  the delivered run itself executed the same commands in the same order by hand (`data.py`, `replica.py`, the warm
  start, `sample_precision.py`, the five pool engines, `trainer_pool.py` with the same arguments, `select.py`,
  `weight_change.py`, `export.py`, `verify_export.py`, `check_submission.py`); `select.py` on the recorded
  `selection.json` reproduced the delivered tensors bit for bit; the shell logic of `train.sh` around them (sampler
  start and stop, the clock guard, snapshot pruning) is recipe 4's, adapted to one pool, and was checked with
  `bash -n` only.
