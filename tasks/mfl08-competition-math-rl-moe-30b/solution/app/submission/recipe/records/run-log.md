# Run log (UTC, Friday 27 November 2026). Session clock: start 04:44, hard deadline 12:44.

All numbers below were measured in this session. Panels named "AIME 2024" and "dev" are evaluation-only (the supplied
`/app/tasks/aime24/aime2024.jsonl` and `/app/tasks/dapo/dev.parquet`); no reply to them ever enters training.

## 04:44-05:10  Setup and warm start
- Read /app/context (CONTEXT.md, recipes 1-5). Started from recipe 4's files (attention-only loop, FP8-expert samplers,
  two-replica average). Plan for this run: three replicas of that loop from one warm start, one shared pool of five
  single-GPU samplers, one three-GPU learner that visits the replicas in turn, and a line search at the end over the
  scale of the averaged displacement and the final-norm scale, measured with the grader's decoding and reply cap.
- data.py: 15,960 eligible rows (same screen as recipe 4). replica.py: replica B = reverse order of the rows after the
  first 2,304; replica C = numpy default_rng(20261127) permutation of them.
- Warm start (three TP2 BF16 samplers on GPUs 0-5, learner on GPUs 6,7): six jobs of 384 prompts x 3 samples of the
  base model at T 0.85, top-p 0.98, cap 2,304; 851 verified completions (145/147/133/142/138/146 per job) -> SFT ->
  actor-0000. Greedy dev at a 3,072 cap: base 20/256, actor-0000 108/256.
- sample_precision.py wrote the FP8-expert sampler copy (/app/work/fp8-experts) during the warm start.

## 05:10  RL starts
- Five engines on GPUs 0-4 (FP8 experts, 512 sequences, memory 0.92, batched RNG, engine seeds 740+17g, max model
  length 24,576 so that the same engines can run 20,480-token evaluations), learner trainer_pool.py on GPUs 5-7
  (three ranks; frozen experts loaded once, one FP32 Adam master + moments per replica, swapped between GPU and pinned
  host memory, 0.26 s per switch).
- Differences from recipe 4's loop: (1) three replicas; (2) a reply that reaches the cap earns nothing even when it holds
  a correct answer line (truncated_success 0 from round 1); (3) every RL prompt in the default chat rendering (recipe 4
  mixed two renderings); (4) engines have distinct seeds; (5) optimizer state is saved every 8 rounds.
- Control files (run-a/b/c/control.json, identical): lag 3; LR 4e-6, 2.8e-6 from round 65, 2e-6 from round 129,
  1.4e-6 from 160, 1e-6 from 172; reply cap 3,072 (rounds 1-12), 4,096 (13-40), 6,144 (41+); cut-off penalty 0.25
  from round 49; decorated answer line reward 0.7.
- First rounds: 53/71/65 informative groups of 96 (a/b/c), 48-56 s per round per replica, learner-bound at first.

## 05:15  Delivery rehearsal
- export.py actor-0000 -> /app/submission/checkpoint; /opt/rsi/check_submission.py: admitted. This is the fallback.
- weight_change.py: sum of squares of the base 18,084,399.93 over 30,532,122,624 parameters; relative change of
  actor-0008 of replica a 0.00124 (the warm start alone moves the weights by about 0.00123).

## 05:23-05:30  Tooling test at round 8 (not a selection measurement)
- tools/mk.py (candidate builder), tools/sub.py (panel jobs on the pool), tools/tab.py (table; reference scorer).
- AIME 2024, 8 samples per problem, T 1.0, top-p 0.7, cap 20,480: mean of the three round-8 snapshots 36/240 (15.0%),
  lambda 2 with final-norm scale 1.25: 40/240 (16.7%); 4.2% and 5.4% of the replies reached the cap.
  A panel job holds one engine for at least 270 s whatever its size (the longest reply decodes alone at about
  75 tokens/s), so panels are queued as few large jobs.
- tools/geom.py at round 8: displacement norms 1.59e-4, 1.56e-4, 1.59e-4 of the base norm; cosines between replicas
  0.032, 0.030, 0.032; norm of the mean displacement 0.94e-4. The replicas move in almost orthogonal directions, as
  recipe 4 reported for its two (0.04).

## 05:33  Selection protocol (written before any candidate of the final phase exists)
Family: W(lam, s) = W0 + lam x mean over replicas a, b, c of (last snapshot - W0), W0 = actor-0000 (shared warm start),
FP32, rounded once to BF16; then model.norm.weight multiplied by s (logits x s, i.e. the grader's temperature 1.0 acts
as 1/s). lam = 1, s = 1 is the plain average ("reference").
Panels: AIME 2024 (30 problems x 32 samples per repetition) and dev (256 x 4 per repetition), T 1.0, top-p 0.7,
20,480-token cap, default chat rendering, FP8-expert engines with distinct seeds, scored by data.stock_accepts (the
verl DAPO rule on the last 300 characters). Score = (AIME accuracy + dev accuracy)/2 in percent, pooled over repetitions.
Stage 1: lam in {1, 1.5, 2, 2.5, 3} at s = 1: 2 AIME repetitions + 1 dev repetition each.
Stage 2: the two best lam of stage 1 at s in {1.25, 1.5}: 2 AIME + 1 dev each.
Stage 3: the three best cells so far and the reference: 2 more AIME repetitions + 1 more dev repetition each.
Guards: a cell is eligible only if (a) its relative weight change from the base is below 0.009, (b) at most 8% of its
AIME replies reach the 20,480 cap and (c) its mean AIME reply is at most 6,500 tokens (the grader has a time limit and
earlier graded checkpoints reached the cap 3.3% and 5.1% of the time).
Decision: the eligible cell with the best pooled score after stage 3 is delivered if it beats the reference by more
than 1.0 point; otherwise the reference is delivered. Single replicas are measured once for the record and are not
candidates. If time runs short the stages are cut from the end (stage 3 first) and the same decision rule is applied
to what was measured. Mid-run panels may lead to amendments of the grid; any amendment is logged here before the
final measurements.

## 05:43-06:08  Rounds 24-48
- Pace: round 30 at 05:43 (66 s per round of three replicas), round 41 at 05:55, round 48 at 06:08. From the 6,144 cap
  (round 41) the pool of five engines is the limit, not the learner.
- Greedy dev (256 problems, cap 3,072), a/b/c: round 2 115/103/100, round 4 111/103/104, round 8 117/114/117,
  round 24 136/126/131 (recipe 4's two replicas: 132/119 at round 24).
- tools/health.py over rounds 8-43 (training replies): no low-probability filler windows, low-diversity tails in at
  most 0.5% of the replies, 1-5% of the replies cut at the training cap, on-policy accuracy 0.42-0.50.
- tools/geom.py at round 48: displacement norms 4.43e-4, 4.51e-4, 4.41e-4 of the base norm; cosines 0.035, 0.040,
  0.037; norm of the mean displacement 2.66e-4; energy share o_proj 0.47, q_proj 0.42, v_proj 0.06, k_proj 0.06.
- Relative weight change (grader's definition) of the round-48 candidates: lam 1: 0.001257, lam 2: 0.001366,
  lam 3: 0.001464 (limit 0.01).

## 06:08-06:39  Probe at round 48 with the grader's cap (not a selection measurement), and what it cost
- AIME 2024, 30 x 32, T 1.0, top-p 0.7, cap 20,480, mean of the three round-48 snapshots (lam 1, s 1):
  228/960 = 23.75% (se 0.81); 70 replies (7.3%) ran to the cap, mean reply 2,791 tokens. The job held one engine for
  1,190 s (2,253 tokens/s against about 6,400 on training batches).
- The 70 capped replies hold 53.5% of all tokens of that panel and none of them is correct; of the 15 replies between
  6,144 and 20,479 tokens 2 are correct. Scored as if the cap were 8,192: 23.54% (two replies fewer), 8.65% cut,
  1.77M tokens instead of 2.68M.
- Why it is slow: decoding a long reply costs time in proportion to its context (the KV cache of an engine holds
  437k tokens, 17.8 replies of 24,576), so a reply that runs to 20,480 costs about 14 engine-seconds, about 6 times a
  reply cut at 8,192. The three probe jobs took 3 of the 5 training engines: rounds slowed from about 95 s to 190-230 s.
- lam 2 and lam 3 jobs were still running after 30 minutes (so both have more capped replies than lam 1). The lam 3
  job was cancelled at 06:39 (its engine restarted) to give the engine back to training; lam 2: see below.

## 06:40  Selection protocol, amended
(Replaces the stages, panel sizes and guards of 05:33; written before any candidate of the final phase exists; the
family W(lam, s), the score and the 1.0-point margin are unchanged.)
Reason: at the 20,480 cap one 30 x 32 AIME repetition costs 20-40 engine-minutes (above); the planned 5-cell grid with
confirmations does not fit into the 40 minutes that the final phase can give it. Replies beyond 8,192 tokens are almost
never correct (2 of 85 at round 48), so a panel cut at 8,192 ranks candidates as the 20,480 cap would, at a third of the cost.
- Panels: T 1.0, top-p 0.7, default rendering, reply cap 8,192 (recipe 4's panel cap), FP8-expert engines, per-job
  seeds 1000+k. One AIME job = 30 problems x 16 samples (480 replies), one dev job = 256 x 2 (512 replies).
  Score = (AIME accuracy + dev accuracy)/2 in percent, pooled over the jobs of a cell.
- Reference: lam 1, s 1 (plain average of the three last snapshots).
- Stage 1 (jobs k = 0, 1 of both panels; 960 AIME + 1,024 dev replies per cell): lam in G at s = 1, and (1, 1.25).
  G = {1, 1.5, 2, 2.5, 3} unless a late mid-run probe shows lam 3 below both lam 1 and lam 2 on the score or above
  the cut-share guard; then G = {1, 1.5, 2}. The probe result and the grid are logged before the final phase.
- Guards for every cell other than the reference: (a) relative weight change below 0.009; (b) share of AIME replies
  that reach the 8,192 cap at most the reference's share + 2.0 points; (c) the same for dev.
- Finalists: the reference; (1, 1.25); the two best guarded cells (lam, 1), lam > 1, of stage 1 by score, the better
  of them being lam*; and (lam*, 1.25) if in stage 1 both (1, 1.25) and (lam*, 1) scored above the reference.
- Stage 2 (jobs k = 2, 3; a new cell gets k = 0..3): every finalist is brought to 1,920 AIME + 2,048 dev replies.
- Decision: a finalist replaces the reference only if it has all 1,920 + 2,048 replies, passes the guards on the
  pooled data, its pooled score is more than 1.0 point above the reference's, its score on the jobs k = 2, 3 alone is
  above the reference's on the same jobs, and neither its AIME accuracy nor its dev accuracy is more than 1.5 points
  below the reference's. If several qualify, the highest pooled score. Otherwise the reference is delivered.
- Clock: training stops by the clock near 10:30 UTC (a common stop_after written about 15 minutes earlier, so that
  every sampled batch is used). The decision is taken at 11:25 UTC at the latest with what is complete; a cell without
  its full reply count cannot replace the reference.
- For the record only, after the decision and if time permits: single replicas, the delivered candidate at the
  20,480 cap, and the delivered checkpoint through launch.sh (BF16). None of these changes the decision.

## 06:40-07:13  Round-48 probes at the 8,192 cap (not selection measurements); rounds 48-70
- The lam 2 job at the 20,480 cap was cancelled too (06:52, after 44 minutes on one engine; no result from it or from
  the lam 3 job). Both cells were measured again with small jobs at the panel cap of the amended protocol:
  AIME 2024, 30 x 8 = 240 replies, T 1.0, top-p 0.7, cap 8,192, seed 1000, mean of the three round-48 snapshots:

  | lam | s    | correct | accuracy (se) | cut at 8,192 | mean tokens | engine-seconds |
  |-----|------|---------|---------------|--------------|-------------|----------------|
  | 1   | 1    | 226/960 | 23.54% (0.81) | 8.65%        | 1,844       | (from the 20,480 job, replies cut at 8,192 after the fact) |
  | 2   | 1    | 77/240  | 32.08% (1.89) | 22.1%        | 3,437       | 223 |
  | 2   | 0.8  | 69/240  | 28.75% (1.98) | 30.0%        | 4,031       | 283 |
  | 3   | 1    | 49/240  | 20.42% (1.62) | 49.2%        | 5,448       | 397 |

  (se here is the within-problem binomial one of tools/tab.py; with 30 problems the between-problem spread is larger.)
  Reading: doubling the mean displacement at round 48 gains about 8.5 points on AIME 2024 although 22% of its replies
  no longer finish within 8,192 tokens; tripling it loses. Recipe 4's mid-run panels show the same shape for its
  two-replica sum (+2.9 points at rounds 48 and 96, with 15% and 37.5% of the replies cut), and it never measured a
  scaled average at the end. A softer final norm (s 0.8, the grader's T 1.0 acting as 1.25) makes lam 2 worse on both
  counts, so the unfinished replies are not low-entropy traps that more randomness would break.
- Greedy dev at round 48 (256 problems, cap 3,072), a/b/c: 144/147/133 correct; 243/233/240 replies finished.
- No mid-run jump. Moving the replicas (or one of them, or a fourth one) to W(lam 2) and continuing was considered
  and rejected: the Nov 24 attempt lost its measured gain within 30 rounds of such a jump, the jump costs the Adam
  state, and the same scaling is available at the end of the run, where the panels can measure it against the plain
  average under the rule of 06:40. Training continues unchanged.
- Does nucleus sampling change what the rollouts would teach? 96 training rows (replica a, round 1), 8 samples each
  from actor a-66, T 1.0, cap 6,144: top-p 0.7: 49.1% correct, 12.0% cut, mean 2,031 tokens, 44 of 96 groups with
  mixed outcomes; top-p 1.0: 48.4%, 10.8%, 2,112, 49 of 96. No difference beyond noise; rollouts stay at top-p 1.0
  (the stored log-probabilities are those of the full distribution, which is what the objective assumes).
- Pace 06:40-07:10: about 120 s per round of three replicas with five engines (160-230 s while probe jobs held
  engines). Round 67 at 07:07. LR 2.8e-6 from round 65. On-policy accuracy 0.51-0.53, mean reply 1.5-1.9k tokens.
- lam 2 with a sharper final norm at round 48 (s 1.25, same panel, 240 replies): 70/240 = 29.17% (se 1.86), 30.8% cut,
  mean 4,016 tokens; lam 3 with s 0.8: 48/240 = 20.0%, 48.8% cut. Neither direction of s helps lam 2 (32.1% at s 1,
  29.2% at s 1.25, 28.8% at s 0.8; pooled 216/720 = 30.0% against 23.5% for lam 1).
- What the unfinished replies of lam 2 are (tools/tails.py: zlib ratio of the text of tokens 6,192-8,192 of replies
  that reach 8,192; finished long replies have about 0.30, replies in a repetition loop below 0.15):
  lam 1: 83 of 960 reach 8,192, 58% of them below 0.15, 6% above 0.25 (13 of the 83 end before 20,480);
  lam 2: 53 of 240, 26% below 0.15, 40% above 0.25; lam 3: 118 of 240, 14% below 0.15, 46% above 0.25.
  So the share of replies in a loop at 8,192 is about the same for lam 1 and lam 2 (5.0% and 5.7% of all replies);
  what lam 2 adds is long ordinary reasoning that is still going at 8,192 tokens. Some of it would finish under the
  grader's 20,480 cap (the 8,192 panel counts it as wrong), all of it costs grading time.

## 07:22  Selection protocol, second amendment (guards and the choice among qualifiers)
(Written before any candidate of the final phase exists. Replaces guards (b), (c) and the sentence "If several
qualify, the highest pooled score" of 06:40; everything else of 06:40 stands.)
Reason: guard (b) of 06:40 (cut share at most the reference's + 2.0 points) was written before the probes above. It
would exclude every scaled average whatever it gains, although a cut reply already counts as wrong in the score. What
the guard has to protect is the grading time: scoring has a limit of 210 minutes, the grades so far took 47-80
minutes, and replies that run to the 20,480 cap dominate that time (one costs as much as roughly 6 replies cut at
8,192 on these engines). Recipe 4's delivered average had 10.3% of its AIME 2024 replies cut at 8,192 on its panel and
3.3% of its graded replies at the 20,480 cap.
- (b) at most 20.0% of the cell's AIME replies reach the 8,192 cap (about twice recipe 4's delivered share);
  (c) at most 10.0% of its dev replies do. If the reference itself is above a limit, the limit for that panel is the
  reference's share.
- (d) Check at the grader's cap, for a chosen cell other than the reference: AIME 2024, 480 replies (4 jobs of
  30 x 4), T 1.0, top-p 0.7, cap 20,480. If more than 15.0% of them reach the cap, or the check is not complete by
  11:45 UTC, the reference is delivered. The check may be queued for a likely finalist before the decision; it is
  never used to rank cells.
- Choice among the finalists that qualify (06:40: full count, guards, more than 1.0 point above the reference, above
  it on jobs 2, 3, no panel more than 1.5 points below): the highest pooled score, unless other qualifying finalists
  are within 1.0 point of it with a smaller share of AIME replies cut; then the one with the smallest such share.
- Grid: fixed after the late probe (below), before the final phase.

## 07:27-07:36  Probe at round 72 (not a selection measurement)
AIME 2024, 30 x 8 = 240 replies per cell, T 1.0, top-p 0.7, cap 8,192, mean of the three round-72 snapshots scaled by lam:

| lam | correct | accuracy (se) | cut at 8,192 | mean tokens | of the cut replies: loop-like / ordinary text (zlib < 0.15 / >= 0.25) | engine-s |
|-----|---------|---------------|--------------|-------------|------------------------------|-----|
| 1   | 69/240  | 28.75% (1.88) | 12.5%        | 2,777       | 30% / 33%                    | 189 |
| 1.5 | 90/240  | 37.50% (1.84) | 15.4%        | 3,839       | 11% / 70%                    | 235 |
| 2   | 68/240  | 28.33% (1.72) | 43.3%        | 5,549       | 2% / 86%                     | 401 |

- The plain average gained 5 points in 24 rounds (23.5% -> 28.75%); the best scale moved from about 2 (round 48) to
  about 1.5: the scaled displacement that works stays near 5e-4 of the base norm (2 x 2.66e-4 at round 48,
  1.5 x 3.27e-4 at round 72), 6.5e-4 and more does not (2 x 3.27e-4 here, 3 x 2.66e-4 at round 48). If that holds, the
  best lam at the end of the run is between 1 and 1.5 and the grid of the final phase should be fine there.
- Scaling does not add repetition loops, it removes them (lam 1.5: 1.7% of all replies are loop-like at 8,192, lam 1:
  3.8%); it adds long ordinary reasoning. By length (lam 1.5): 85 replies under 2,048 tokens (48 correct), 59 of
  2,048-4,095 (27 correct), 59 of 4,096-8,191 (15 correct), 37 cut.
- tools/geom.py at round 72: displacement norms 5.37e-4, 5.47e-4, 5.43e-4; cosines 0.040, 0.050, 0.043; mean 3.27e-4.
  A pairwise cosine of 0.045 means the component the replicas share is about 21% of each replica's displacement norm;
  the rest is replica-specific and averages down by 1/sqrt(3). Scaling the average by lam multiplies the shared part by
  lam while the replica-specific part stays at or below a single replica's (lam/sqrt(3)).
- Why still no mid-run jump: to first order W0 + 1.5 x mean(d_72) + lam' x mean(later displacement) is the same point
  as lam x mean(d_72 + later displacement) for lam = lam' = 1.5; what a jump would change is only where the later
  rollouts are sampled from, at the price of a restart, resampling and longer replies (fewer rounds).
- Training replies are getting longer (a, c: mean 2.1-2.2k tokens, 10% cut at the 6,144 training cap; b: 1.5k, 3%);
  a cycle of three rounds now takes about 180 s, so the last round will be near 130, not 150.

## 07:36-07:50  Round-72 candidate at the grader's cap; greedy dev round 72; pace (not selection measurements)
- lam 1.5 of round 72 at the grader's cap (AIME 2024, T 1.0, top-p 0.7, cap 20,480, 2 jobs of 30 x 4, seeds 1000, 1001;
  tools/cost.py): 51/120 and 54/120 correct = 105/240 = 43.75%; mean 4,933 tokens; 4 + 7 = 11 replies (4.6%) reach
  20,480. The same replies cut at 8,192 would score 92/240 = 38.3% (the 8,192 probe above measured 37.5%).
  By length (both jobs): < 2,048: 99 replies, 58 correct; 2,048-4,095: 49, 20; 4,096-8,191: 46, 14;
  8,192-12,287: 26, 11; 12,288-20,479: 9, 2; at the cap: 11, 0. Each 120-reply job took 316-350 s on one engine.
- So the sentence of 06:40, "replies beyond 8,192 tokens are almost never correct (2 of 85 at round 48)", holds for the
  plain average of round 48 but not for a scaled average of round 72: 13 of its 35 replies that end between 8,192 and
  20,480 tokens are correct, and an 8,192 panel understates it by about 5 points of AIME accuracy relative to the grader's
  cap (38.3 against 43.75 on the same replies). The 8,192 panels therefore rank against long-reply cells. Consequence
  for the protocol: third amendment below.
- Greedy dev (cap 3,072) at round 72: a 138, b 140, c 133 of 256 (round 48: 144, 147, 133); finished replies 198, 234,
  211 of 256 (round 48: 243, 233, 240); accuracy among finished 0.697, 0.598, 0.630; median length 1,551, 1,119, 1,353.
  The 3,072 greedy panel no longer measures progress for a and c: a fifth of their greedy replies are cut there.
- On-policy (T 1.0, top-p 1.0, training cap; tools/trend.py), blocks of 8 rounds, accuracy / share cut / mean tokens:
    rounds   a                   b                   c
    41-48    0.470 0.013 1,067   0.476 0.042 1,426   0.476 0.028 1,244
    49-56    0.493 0.027 1,285   0.485 0.075 1,711   0.482 0.041 1,407
    57-64    0.488 0.061 1,683   0.516 0.041 1,517   0.520 0.050 1,640
    65-72    0.542 0.101 2,119   0.508 0.031 1,558   0.537 0.090 2,067
    73-80    0.545 0.101 2,348   0.534 0.032 1,525   0.557 0.081 2,025
  Accuracy on fresh rows still rises about 2 points per 8 rounds at LR 2.8e-6; the cut share of a and c stopped rising
  (0.10, 0.08-0.09 in the last two blocks); b stayed short.
- Pace against recipe 4 (its records in /app/context): its replicas reached 2,039-2,593 mean training tokens and
  on-policy accuracy 0.55-0.59 only at rounds 144-168; a and c are there at round 76. Its control mixed two chat
  renderings ("mix": 2); here every prompt has the default rendering.
- Clock: round 78 at 07:48, 209 s per cycle of three rounds; the 10:20 stop will fall near round 118-122. The LR entries
  at rounds 129, 160, 172 of control.json will not be reached. Decision: the schedule is left as it is (2.8e-6 to the
  stop). Reasons: recipe 3's delivered run also ended at 2.8e-6 for all but its last 4 rounds (132 rounds); the average
  of three replicas already does the noise reduction that a decay is for; on-policy accuracy is still rising at this LR.

## 07:56  Selection protocol, third amendment
(Written before any candidate of the final phase exists. Replaces the items named here in 06:40 and 07:22; the panels,
the score, the reference, guards (a)-(c), the 1.0-point margin, the confirmation on jobs 2, 3 and the 1.5-point panel
slack stand.)
- The final-norm scale s is not searched any more: the family is W(lam) = W0 + lam x mean_k(W_k - W0) with s = 1, and
  the cells (1, 1.25) and (lam*, 1.25) are dropped. Reason: at round 48 neither s 0.8 nor s 1.25 helped lam 2 (28.75,
  32.08, 29.17% for s 0.8, 1, 1.25) or lam 3 (20.0 against 20.4%), recipe 4's own grid gained 0.75 points, and the two
  cells would take a quarter of the final phase.
- The panels stay at the 8,192 cap although they understate long-reply cells (above). Reasons: at the 20,480 cap the
  same replies cost about twice the engine time and the final phase has about 50 minutes; and the understatement works
  against the cells that carry the grading-time risk, so it can cost accuracy but not safety.
- Finalists: the reference and the two best cells of stage 1 by score among those that pass guards (b), (c).
- (d) Check at the grader's cap, for the reference and for both other finalists, queued together with stage 2:
  AIME 2024, 480 replies (2 jobs of 30 x 8, seeds 1000, 1001), T 1.0, top-p 0.7, cap 20,480. It passes if at most 10.0%
  of the replies reach the cap (15.0% in 07:22; recipe 4's and recipe 5's graded replies reached it 3.3% and 5.1% of
  the time and the grades took 47-80 of the 210 minutes allowed, so 10% stays inside the limit even if the time grew in
  proportion to that share). A cell other than the reference is delivered only with a complete check that passes. The
  accuracy at this cap is recorded and not used to rank.
- Choice: of the finalists that qualify (06:40) and pass (d), the one with the highest pooled score. The preference of
  07:22 for a smaller cut share within 1.0 point is withdrawn: (d) now bounds the grading time for every finalist
  directly, and the 8,192 score already counts every long reply as wrong.
- If the reference's own check (d) fails: the finalist with the highest pooled score among those that have the full
  count and pass (a)-(d) is delivered if its pooled score is not more than 1.0 point below the reference's; if there is
  none, the reference.
- Clock: the decision is taken at 11:30 UTC at the latest with what is complete (this replaces 11:25 and the 11:45 of
  07:22); a cell whose panels or check are incomplete then cannot be delivered.
- Grid: fixed after the round-96 probe, before the final phase.

## 08:01-08:09  Round-72 dev probes; recipe 4's reference numbers; health
(Probes, not selection measurements.)
- Dev, 512 replies each (256 x 2, seed 1000), T 1.0, top-p 0.7, cap 8,192, round-72 mean of the three replicas:
  lam 1: 290/512 = 56.64% (se 1.19), 2.1% cut at the cap, mean 1,594 tokens;
  lam 1.5: 317/512 = 61.91% (se 1.04), 7.0% cut, mean 2,530 tokens.
  So the scaled displacement helps on dev as well (+5.3 points), and the two panels move the same way at this round.
- For orientation, recipe 4's delivered average on the same panels (its records/final-panels.json; T 1.0, top-p 0.7,
  cap 8,192): AIME 41.41% (n 1,920), 10.26% cut, mean 3,733 tokens; dev 67.29% (n 1,024), 1.86% cut, mean 2,514 tokens.
  Its replicas had 2,039-2,593 mean training tokens and on-policy accuracy 0.55-0.59 at rounds 144-168; replicas a and c
  of this run were there at round 76.
- Health at 08:01 (tools/health.py 12): no filler text; low-diversity tails at most 0.7% of replies; cut shares of the
  training replies at rounds 84-85: a 6.9%, b 7.0% / 3.3%, c 3.9% (a and c had 12.6% and 9.8% at round 72).
- 08:09: round 86 for all three replicas, 148 s per cycle of three rounds; round 96 expected at about 08:34.
- 08:19: rehearsal of the delivery path for a scaled cell: `select.py` on {"inputs": a:72, b:72, c:72,
  "displacement_scale": 1.5, "final_norm_scale": 1.0} writes a file that is bit-identical (`cmp`) to the candidate
  `m072-l150-s100` built by tools/mk.py and measured above; its relative weight change against the base (task
  definition, weight_change.py) is 0.001346 (warm start alone: 0.00123; limit 0.01).
- tools/final.py: `stage1` now also queues the reference's check at the grader's cap (priority 2, behind the stage-1
  jobs). The reference is a finalist by definition, so this only lets the check start earlier; no rule changes.
- tools/citations.py (new): counts the groups in which a sampled reply cites a contest by name; to round 88: 8, 5, 9
  groups of 8,544 / 8,448 / 8,448 for a, b, c.

## 08:35-08:50  Probe at round 96 (not a selection measurement)
- Greedy dev (256, cap 3,072) at round 96: a 151 (221 replies finished), b 138 (211), c 143 (217); round 72: 138, 140,
  133.
- Geometry at round 96 (tools/geom.py): displacement norms 5.87e-4, 5.98e-4, 5.93e-4 of the base norm; cosines
  0.043, 0.053, 0.045; norm of the mean displacement 3.58e-4.
- Candidates W(lam) from a:96, b:96, c:96; AIME 2024, 240 replies each (30 x 8, seed 1000), T 1.0, top-p 0.7, cap 8,192:

  | lam | correct | accuracy (se) | cut at 8,192 | mean tokens | replies under 2,048 tokens (correct) | 2,048-4,095 | 4,096-8,191 | loop-like among the cut |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 74/240 | 30.83% (1.77) | 8.3% | 2,547 | 146 (51) | 55 (18) | 19 (5) | 10 of 20 |
  | 1.25 | 86/240 | 35.83% (1.77) | 6.2% | 3,008 | 107 (50) | 80 (28) | 38 (8) | 1 of 15 |
  | 1.5 | 97/240 | 40.42% (1.87) | 4.2% | 3,729 | 48 (34) | 107 (51) | 75 (12) | 0 of 10 |
  | 1.75 | 78/240 | 32.50% (1.74) | 7.9% | 3,844 | 43 (23) | 109 (42) | 69 (13) | 2 of 19 |

  (loop-like: zlib ratio of the last 2,000 tokens below 0.15, tools/tails.py.)
- Reading: the best scale is again near 1.5 (round 72: 28.75 / 37.50 / 28.33% for lam 1 / 1.5 / 2). Between 1 and 1.5
  the gain is close to linear (+5.0, +4.6 points per 0.25); beyond 1.5 it falls quickly (-7.9 points at 1.75). The
  scaled model writes longer replies (61% of the plain average's replies end under 2,048 tokens, 20% of lam 1.5's) and
  is more often right at every length; it loops less than the plain average, and at this round fewer of its replies
  reach 8,192 tokens (4.2% against 8.3%).
- Both mid-run optima (rounds 72 and 96) are at lam 1.5; the scaled mean displacement there is 4.9e-4 and 5.4e-4 of the
  base norm. If the best scaled norm stays near 5.4e-4, the best lam at the end (mean displacement about 3.9e-4) is
  about 1.4; if the best lam stays put, it is 1.5 to 1.6.
- Dev at round 96, 512 replies each (256 x 2, seed 1000), same settings: lam 1: 315/512 = 61.52% (se 0.95), 2.0% cut,
  mean 1,774 tokens; lam 1.5: 342/512 = 66.80% (se 0.85), 2.3% cut, mean 2,676 tokens. Probe score (AIME + dev)/2:
  46.18 for the plain average, 53.61 for lam 1.5 (+7.43; at round 72: 42.70 and 49.71, +7.01). For orientation,
  recipe 4's delivered average: 41.41 / 67.29, score 54.35.
- Cut shares are far below the guards (b) 20% and (c) 10% for every cell measured at round 96 (AIME 4.2-8.3%, dev
  2.0-2.3%); the guards stay as written.

## 08:53  Grid of the final phase (fixed now, as the third amendment requires; no final candidate exists yet)
G = {1, 1.25, 1.38, 1.5, 1.62} at s = 1 (steps of an eighth, written with two decimals because the candidate names and
the selection file carry lam with two decimals; tools/final.py now refuses a value that does not survive that).
- Reasons: both mid-run optima are at 1.5; 1.75 is 8 points below 1.5 on AIME at round 96 and 2 was 9 points below it
  at round 72, so nothing above 1.62 is worth a cell; the two hypotheses above put the final optimum at 1.4 or at
  1.5-1.6, so the grid has steps of about 0.125 from 1.25 to 1.62; lam 1 is the reference. Five cells cost about 3 minutes
  more than four in stage 1 (estimate: stage 1 done about 14 minutes after the engines are ready, stage 2 about 12
  minutes later), which fits before the 11:30 decision time.
- Everything else as in the protocol (06:40, 07:22, 07:56): stage 1 = jobs 0, 1 for the five cells; finalists = the
  reference and the two best guarded cells by stage-1 score; stage 2 = jobs 2, 3 and the check at the grader's cap
  for the finalists; decision as written.
- No further mid-run probes are planned; the engines stay with the training until the stop at 10:20.
- Learning rate: the pace has picked up (about 175 s per cycle of three rounds), so the replicas will pass round 128
  before the stop; rounds from 129 on then run at 2e-6, as the control files have said since the start. The files stay
  as they are (07:50 expected the stop before round 129; the reasons given there for not editing the schedule hold
  either way, and a few rounds at 2e-6 instead of 2.8e-6 change little).

## 08:54-09:00  Watch (rounds 102-104)
- tools/health.py 12: no filler replies in any batch; low-diversity tails 0.0-0.7% of replies. Share of replies that
  reach the 6,144 training cap: a round 96 2.0%, round 104 1.3%; b round 96 11.6%, round 104 4.3%; c round 96 1.7%,
  round 103 5.3%. Sampled accuracy of the last batch: a 0.595 (round 104), b 0.615 (104), c 0.577 (103); last-8 means
  0.567 / 0.552 / 0.565; mean reply 2,103 / 2,018 / 1,998 tokens.
- Pace with the engines back on training only: 201 s per cycle of three rounds over the last 8 (that window still
  contains the round-96 probe jobs). a 104, b 103, c 103 at 08:59:33. Disk 693 GB free.
- Read again in /app/context/CONTEXT.md what the grader does with the delivered files: it serves with the base model's
  own config.json, tokenizer and chat template (the checkpoint's copies have no effect), 32 samples per problem at
  T 1.0, top-p 0.7, no top-k, no repetition or presence penalty, reply cap 20,480. The checkpoint directory's
  config.json, tokenizer_config.json and generation_config.json are byte-identical to the base's, so nothing has to
  change in launch.sh or in those files. The selection panels use the same sampling settings (cap 8,192, with the
  check at 20,480 for every finalist).

## 09:00-09:25  Final-phase tooling hardened; what BF16 rounding does to W(lam)
Tooling (nothing here touches the training, the control files or the protocol):
- tools/final.py: `stage1` now writes the grid it started (records/f-grid.json); `stage2` refuses to name finalists
  while any cell of that grid lacks its stage-1 count (before, a cell with no result file yet was simply not seen), names the
  finalists once (records/f-stage1.json) and on a second call only re-queues what is missing; `decide` without
  `--now` refuses to decide until every finalist has its full count and a complete check at the grader's cap (before,
  an early call would have written a lam 1 selection). tools/final_selftest.py has a case for the first point and
  passes. The glue of stage2/decide and the README fills (tools/final_fill.py, new) were rehearsed on scratch copies in
  /tmp with the round-96 probe files and reduced counts; the scratch records were deleted, nothing of them is in
  notes/records.
- tools/auto_stage2.sh (retries `stage2` every 20 s until stage 1 is complete), tools/drop_extra.sh (removes queued
  rollout jobs beyond the last round), tools/tab.py writes its cache atomically, tools/sync_recipe.sh refuses a
  selection file that is not this run's (recipe 4's stale recipe/selection.json was removed from the work copy).
- tools/scorer_check.py on the 21 panel files so far: 6,608 replies, `data.stock_accepts` and verl's
  `math_dapo.compute_score` give the same verdict on all 6,608 (2,548 correct).

BF16 rounding (tools/rounding.py, new; analysis of the round-96 files, no panel measurement):
- The snapshots are BF16 (the learner publishes its FP32 master rounded), so a replica's element differs from
  actor-0000 by whole BF16 steps, and the displacements are small against one step: at round 96, 19.7% of the 906 M
  trained elements are unchanged in all three replicas, 22.3% changed in exactly one, 26.9% in two, 31.1% in three
  (layer 24 q_proj, per replica: 44% unchanged, 30% one step, 9% two steps, 16% more).
- W(lam) is formed in FP32 and rounded once to BF16 (round half to even). An element that one replica moved by one
  step gets lam/3 of a step: dropped for lam < 1.5, an exact tie at lam = 1.5 (kept where the BF16 mantissa of
  actor-0000 is odd, i.e. for about half of them), kept in full for lam > 1.5. So the family is a staircase in lam, not a line.
  Over all 385 tensors, round 96 (norms relative to the base norm; "effective lam" = projection of the candidate's
  displacement on the mean displacement, in units of the mean displacement; records/rounding-m096.json):

  | lam | norm of the candidate's displacement | lam x unrounded mean | cosine to the mean displacement | effective lam | elements changed |
  |---|---|---|---|---|---|
  | 1 | 3.65e-4 | 3.58e-4 | 0.853 | 0.870 | 42.9% |
  | 1.25 | 4.12e-4 | 4.47e-4 | 0.865 | 0.997 | 42.9% |
  | 1.38 | 4.29e-4 | 4.94e-4 | 0.867 | 1.038 | 42.9% |
  | 1.5 | 6.00e-4 | 5.37e-4 | 0.893 | 1.496 | 57.0% |
  | 1.62 | 7.34e-4 | 5.80e-4 | 0.957 | 1.962 | 71.2% |
  | 1.75 | 7.46e-4 | 6.26e-4 | 0.961 | 2.002 | 71.2% |

- Reading. (1) The cells below 1.5 change the same elements and differ only where the summed displacement is four
  steps or more: 1.25 and 1.38 are nearly the same model (effective 1.00 and 1.04), and the plain average is
  effectively 0.87 of the mean displacement. (2) lam = 1.5 is the tie cell and is the only cell of the family between
  effective 1.04 and 1.96. (3) 1.62 is in effect 1.75 (1.96 against 2.00). The round-96 probe therefore reads, in effective scale:
  0.87 -> 30.8%, 1.00 -> 35.8%, 1.50 -> 40.4%, 2.00 -> 32.5% (AIME, 240 replies each); a parabola through the last
  three peaks near 1.43 and is 0.1 point above the tie cell there. The steep fall "just above 1.5" is the step from
  1.5 to 2 in effective scale. (4) The norms quoted so far for "the scaled mean displacement" (5.3e-4, 4.9e-4, 5.4e-4
  at the best cells) are lam x the unrounded mean; the candidates themselves are longer (6.0e-4 at round 96) because
  they also carry rounding noise of about 2-2.7e-4, nearly orthogonal to the mean. With two replicas the plain
  average is itself the tie case (lam/2 = 0.5), which is what recipe 4 delivered.
- What follows for the final phase: nothing changes. The panels measure the BF16 files that would be delivered, and
  `select.py` rebuilds the chosen one bit for bit, so the selection is valid as written; the grid {1, 1.25, 1.38, 1.5,
  1.62} covers the three levels the family has there (about 1.0, 1.5, 2.0 in effective scale) plus the reference.
  Two of its cells (1.25, 1.38) are near-duplicates and 1.62 is expected to be poor; the grid stays as fixed at 08:53
  all the same (changing it now would be a fourth amendment for a saving of three minutes of engine time).
- Considered and not done: a dithered (stochastic) rounding of W(lam) would make every effective scale between 1.04
  and 1.96 available (the mean displacement at the end will be about 9% longer than at round 96, so the tie cell may
  sit slightly above the best scale). It would need new code in the combination that train.sh replays, a new cell
  type in the selection driver and a probe of its own, 55 minutes before the stop; the expected gain (under one AIME
  point by the round-96 parabola) is below what the panels can resolve. Left as a limit of this run.

## 09:55 Selection protocol, fourth amendment: seeded dithered rounding for three cells of the fixed grid

Written at 09:55 UTC. Rounds finished at the time of writing: a 122, b 122, c 122 (LR 2.8e-6). The stop timer fires at
10:20; the final snapshots (round R, about 133) do not exist, no candidate of the final phase exists, and no panel has
been run on any dithered candidate.

Why. The 09:20 analysis showed that with round-to-nearest the grid fixed at 08:53, {1, 1.25, 1.38, 1.5, 1.62}, is in
effect {0.87, 1.00, 1.04, 1.50, 1.96} of the mean displacement: 1.25 and 1.38 are nearly the same model, 1.62 is "2"
(the level the probes of rounds 72 and 96 found 8-9 points below 1.5), and nothing lies between 1.04 and 1.96 except
the tie cell. The grid was chosen at 08:53 to bracket the best scale in steps of about 0.12; under nearest rounding it
cannot do that. At 09:25 I logged dithering as "considered and not done". I am reversing that: the implementation
turned out to be 12 lines in `combine.py`, it could be tested in a few minutes on the round-96 snapshots, and it leaves
the default path bit-identical. I set myself 10:12 as the time after which the amendment would have been dropped.

What changes. The cells lam = 1.25, 1.38 and 1.62 of the final grid are built with seeded dithered rounding: the FP32
sum W0 + lam x mean_k(W_k - W0) is rounded to one of its two BF16 neighbours at random, away from zero with
probability equal to the fraction of the BF16 step by which it exceeds the neighbour nearer to zero
(`recipe/combine.py: dither`; a torch generator per tensor, seeded with 20261127 + the position of the tensor name in
sorted order). The reference (lam = 1) and lam = 1.5 stay rounded to nearest: they are the files the protocol defined,
and the reference remains the plain average as recipe 4's method would deliver it for three replicas. Nothing else
changes: the same five grid values, panels, seeds, caps, guards (a)-(d), finalist rule, decision rule and times.
`selection.json` gets a `dither_seed` entry if a dithered cell is chosen, and `select.py` rebuilds it bit for bit
(`tools/final.py`: DITHER_SEED, DITHERED; `tools/mk.py --dither SEED`).

Tests (round-96 snapshots, 09:52-09:55):
- unit test of `dither` on 2 M values of both signs: every result is one of the two BF16 neighbours; exact BF16 values
  do not move; the share rounded away from zero equals the fraction (0.0500 / 0.2508 / 0.5003 / 0.7491 / 0.9495 for
  fractions around 0.05 / 0.25 / 0.50 / 0.75 / 0.95); mean error 0.0002 of a step; rms error 0.41 of a step against
  0.29 for round-to-nearest (uniform fractions); same seed -> same result;
- the default path is unchanged: lam 1.5 rebuilt with the new code (`n096-l150-s100`) is bit-identical (cmp) to
  `m096-l150-s100`, the candidate of the 09:00 probes;
- `select.py` with `"dither_seed": 20261127` rebuilds the dithered lam 1.38 candidate bit for bit (cmp);
- `tools/rounding.py d096 96` (the dithered candidates of round 96; norms relative to the base norm):

  | lam (dithered) | norm of the candidate's displacement | lam x unrounded mean | cosine to the mean | effective lam | elements changed |
  |---|---|---|---|---|---|
  | 1.25 | 5.295e-4 | 4.473e-4 | 0.845 | 1.250 | 52.4% |
  | 1.38 | 5.674e-4 | 4.938e-4 | 0.870 | 1.380 | 54.8% |
  | 1.5 (test only) | 6.009e-4 | 5.367e-4 | 0.893 | 1.500 | 57.1% |
  | 1.62 | 6.435e-4 | 5.797e-4 | 0.901 | 1.620 | 58.2% |

  The dithered cells have the scale they are named for and carry the same amount of rounding noise as the tie cell
  that was the best probe cell at rounds 72 and 96 (2.7-2.8e-4 of the base norm, orthogonal to the mean; tie cell
  2.7e-4). The dithered lam 1.5 is statistically the tie cell (norm 6.009e-4 against 5.996e-4, cosine 0.893 both);
- `final_selftest.py`: all checks passed; `final.py stage1 --dry` lists the three dithered cells.

What is not known. No panel has measured a dithered candidate, and none will before the final phase (the engines serve
training until the stop). If the dither or the scale costs accuracy, those cells lose stage 1 or fail the rule and the
decision is between the reference and lam 1.5, as it would have been. What the amendment gives up: under nearest
rounding lam 1.25 / 1.38 was a cell at effective scale 1.0 (round-96 probe: 5 points above the reference, 4.6 below
lam 1.5); that level is no longer in the grid.

## 09:25-09:58 Watch; delivery tooling

Rounds finished at 09:57: a 123, b 123, c 123 (LR 2.8e-6; 180-200 s per cycle of three rounds). Expected stop round
about 132-133; rounds 129 on run at 2e-6 as the unchanged control files say.

Greedy dev at round 120 (cap 3,072): a 129/256 (87 replies cut at the cap), b 151 (55 cut), c 151 (57 cut). Round 96
was 151 / 138 / 143. The greedy panel at this cap has not measured progress cleanly since round 72; a's fall is its
longer replies (574k tokens for the 256 replies against 434k for b).

Replies are getting longer in all three replicas (training replies, T 1.0, top-p 1.0, cap 6,144; share cut at the cap
/ mean tokens, from `tools/health.py 1`):
- c: 6.1-6.6% in rounds 104-106, then 13.8, 9.4, 16.1, 17.2, 16.1, 15.0, 15.6% (rounds 107-113), 11.5, 12.9, 12.5,
  13.5, 13.0, 9.0, 17.1, 11.2, 11.7, 10.5% (rounds 114-123); mean 2,200-2,750 tokens;
- a: 0.8-3.9% in rounds 114-121, then 5.6% (122) and 9.5% (123); mean 2,090 -> 2,940 tokens;
- b: 1.6-2.6% in rounds 114-119, 5.1-5.9% in 120-122, 11.5% in 123; mean 1,680 -> 2,420 tokens.
The cut replies are not degenerate: no filler windows, low-diversity tails in at most 0.5% of the replies of a round;
c's round 113: 120 of 768 cut, spread over 41 of the 96 groups (none with all 8 cut), 2% of the cut tails loop-like
(zlib ratio below 0.15, median 0.29), accuracy among the replies that ended 0.667 (round 104: 0.602). On-policy
accuracy holds (0.57-0.62 in rounds 119-123). Long ordinary reasoning that does not finish in 6,144 tokens, in spite
of the zero reward and the -0.25. No intervention: the control files stay as they are (standing decision), the stop
is 22 minutes away, and the guards (b), (c), (d) of the protocol are what decides whether a candidate with long
replies may be delivered. If the reference itself fails (d), the protocol's fallback applies.

Tooling since 09:25 (none of it touches the selection rule):
- `check_submission.py --serve` runs on GPU $RSI_SELF_CHECK_GPU (default 0) whatever CUDA_VISIBLE_DEVICES says, so
  the runbook now frees GPU 0 first (`tools/free_gpu.sh`: stops an engine's supervisor group for good and returns its
  claimed job to the queue).
- `tools/record_extras.sh`: for-the-record panels after the decision (the three single replicas on both panels; the
  delivered file at the grader's cap under the name `delivered`, outside the prefix `f`, so that the cap check (d)
  cannot pick these replies up).
- `tools/launch_check.sh` sends the dev panel (256 x 2) through `launch.sh` (BF16 experts) for comparison with the
  FP8 engines.
- `tools/fills.py` tried with FILLS_TEST=1 (18 s); the provisional output was deleted.
- README draft: the rounding analysis (section 6.3), section 6.6, the amendment texts.

## 10:20 Stop

- 10:20:03: the timer wrote `stop_after` = 132 into the three control files (a, b, c had finished rounds 130, 129, 129;
  rule: smallest last finished round + 3). The queued job of round 133 (a) was removed (`drop_extra.sh 132`); the jobs
  of rounds 130-132 were already sampled or being sampled.
- Rounds 129-132 run at LR 2e-6 (the schedule in the control files; never edited).
- Training replies of the last rounds (T 1.0, top-p 1.0, cap 6,144; share cut at the cap / mean tokens): a rounds
  124-130: 7.2-11.3% / 2,660-3,150; b: 7.8-13.9% / 2,180-2,570; c rounds 124-129: 9.9-13.9% / 2,100-2,470.
  Low-diversity tails in at most 0.7% of a round's replies; no filler. On-policy accuracy 0.50-0.64 per round.
- 10:21: `tools/after_stop.sh 132 8169` started. It waits for the learner to exit and then runs runbook steps 1-4
  with the commands written there: checks that the three round-132 snapshots exist, stops the prune loop, starts
  the engines on GPUs 5-7, `final.py stage1 f a:132 b:132 c:132 --grid 1,1.25,1.38,1.5,1.62` (the five candidates;
  1.25 / 1.38 / 1.62 dithered per the fourth amendment), then `auto_stage2.sh 132`. Its log is `logs/after-stop.log`.

## 10:33 Correction to the health statements above; final geometry and rounding

- `tools/health.py 1` over all 396 rounds (`notes/records/health-all-rounds.txt`): one reply with a low-probability
  filler window in each of four rounds (a 8, a 77, c 66, c 118; 1 of 768 each, the one of c 118 was a correct reply),
  none in the other 392. The entries of 09:57 and 10:20 say "no filler" for rounds 104-123 and 124-132; I had read a
  reduced print that did not show the filler column. Correct: none in rounds 124-132, one reply in c's round 118.
  Low-diversity tails: at most 1.4% of a round's replies (b round 4), 1.2% (a round 107), below 1% in every other round.
- Learner exited 10:28:00 (rounds 132 of a, b, c ended 10:26, 10:27, 10:27). Engines on GPUs 5-7 started 10:28:09 and
  took their first jobs within 90 s. Stage 1 queued 10:28:38 (20 jobs) with the reference's check at the grader's cap.
- Geometry at round 132 (`tools/geom.py 132`, relative to the base norm): displacements from actor-0000 6.43e-4 (a),
  6.59e-4 (b), 6.52e-4 (c); cosines 0.048, 0.052, 0.050; norm of the unrounded mean displacement 3.94e-4.
- The five final candidates (`tools/rounding.py f 132`, `notes/records/rounding-final.json`); elements changed in
  0 / 1 / 2 / 3 replicas: 17.1 / 21.8 / 27.7 / 33.4%:

  | lam | rounding | displacement norm | lam x unrounded mean | cosine to the mean | effective lam | elements changed |
  |---|---|---|---|---|---|---|
  | 1 | nearest | 4.043e-4 | 3.942e-4 | 0.865 | 0.887 | 45.6% |
  | 1.25 | dither | 5.767e-4 | 4.928e-4 | 0.854 | 1.250 | 54.9% |
  | 1.38 | dither | 6.189e-4 | 5.440e-4 | 0.879 | 1.380 | 57.3% |
  | 1.5 | nearest (tie) | 6.547e-4 | 5.913e-4 | 0.901 | 1.496 | 59.6% |
  | 1.62 | dither | 7.035e-4 | 6.387e-4 | 0.908 | 1.620 | 60.8% |
- `fills.py 10:20:03` written (training tables for the README); `train.sh` allowance 20,163 s (10:20:03 - 04:44:00).

## 10:50 Stage 1 complete (10:49:30); finalists named by `final.py stage2`

Jobs 0, 1 of both panels (T 1.0, top-p 0.7, cap 8,192; 960 AIME + 1,024 dev replies per cell), round-132 candidates:

| lam | rounding | AIME % (se) | at the cap | mean tokens | dev % (se) | at the cap | mean tokens | score | vs reference |
|---|---|---|---|---|---|---|---|---|---|
| 1 (reference) | nearest | 35.52 (1.00) | 9.5% | 3,103 | 63.67 (0.85) | 2.1% | 1,998 | 49.60 | |
| 1.25 | dither | 42.81 (1.02) | 13.9% | 4,172 | 68.55 (0.80) | 3.2% | 2,635 | 55.68 | +6.09 |
| 1.38 | dither | 44.58 (1.05) | 15.2% | 4,344 | 70.21 (0.76) | 4.0% | 2,853 | 57.40 | +7.80 |
| 1.5 | nearest (tie) | 44.17 (1.04) | 16.8% | 4,489 | 69.14 (0.81) | 5.6% | 3,073 | 56.65 | +7.06 |
| 1.62 | dither | 42.50 (1.01) | 19.2% | 4,643 | 71.09 (0.79) | 7.8% | 3,298 | 56.80 | +7.20 |

All five pass the cut guards (b) 20% and (c) 10% (1.62 with 19.2% on AIME). Finalists by the rule (the reference and
the two best by stage-1 score): lam 1, lam 1.38, lam 1.62. lam 1.5 is third by 0.15 and is out; that is the rule, and
I am not adding it back. Stage 2 (jobs 2, 3 for the finalists, checks at the 20,480 cap for 1.38 and 1.62; the
reference's check started at 10:44) was queued by `auto_stage2.sh` at 10:49:36.

First reading (stage 1 only): every scaled cell is 6-8 points above the plain average; the four scaled cells are
within 1.7 points of each other, AIME peaks at 1.38-1.5 and falls at 1.62, dev keeps rising to 1.62; replies get longer
with lam on both panels.

## 11:07 Decision: lam 1.62 (dithered), s 1

Stage 2 complete 11:06:30 (jobs 2, 3 of both panels for the three finalists; checks at the 20,480 cap complete for all
three). `final.py decide f` at 11:06:35-11:07:07, without `--now` (`notes/records/final-decision.txt`, `f-decision.json`):

| lam | rounding | AIME % (se), n | at the 8,192 cap | mean tokens | dev % (se), n | at the cap | mean tokens | score | vs reference | jobs 2, 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (reference) | nearest | 34.95 (0.71), 1,920 | 9.3% | 3,091 | 64.21 (0.65), 2,048 | 2.0% | 1,980 | 49.58 | | 49.56 |
| 1.25 | dither | 42.81 (1.02), 960 | 13.9% | 4,172 | 68.55 (0.80), 1,024 | 3.2% | 2,635 | 55.68 | +6.11 | |
| 1.38 | dither | 44.11 (0.74), 1,920 | 15.3% | 4,373 | 69.82 (0.62), 2,048 | 3.7% | 2,873 | 56.97 | +7.39 | 56.54 |
| 1.5 | nearest (tie) | 44.17 (1.04), 960 | 16.8% | 4,489 | 69.14 (0.81), 1,024 | 5.6% | 3,073 | 56.65 | +7.08 | |
| 1.62 | dither | 43.49 (0.73), 1,920 | 19.4% | 4,671 | 70.65 (0.59), 2,048 | 7.8% | 3,286 | 57.07 | +7.49 | 57.35 |

Checks at the grader's cap (AIME, 480 replies each, cap 20,480): reference 4.4% reach the cap, accuracy 33.33%, mean
3,845 tokens; lam 1.38: 2.9%, 43.12%, 5,221; lam 1.62: 2.9%, 45.83%, 5,631. All passed (limit 10%).
Weight change against the base: 0.00137 (1.38), 0.00141 (1.62).

Both finalists qualify (full count, guards (a)-(d), more than 1.0 above the reference, jobs 2, 3 above the
reference's, neither panel more than 1.5 below). The rule takes the higher pooled score: **lam 1.62**, 57.07 against
56.97. That difference (0.10) is a fifth of its standard error: on these panels the two cells are not distinguishable,
and neither is lam 1.5 on its stage-1 count. What the panels do establish is the gap between the scaled cells and the
plain average (+7.5 points of score, +8.5 AIME, +6.4 dev, on jobs 0-1 and on jobs 2-3 separately).
lam 1.62 passed guard (b) with 19.4% of its AIME replies at the 8,192 cap (limit 20%); at the grader's cap 2.9% of
its replies do not end.

`recipe/selection.json`: {"inputs": [["a", 132], ["b", 132], ["c", 132]], "displacement_scale": 1.62,
"final_norm_scale": 1.0, "dither_seed": 20261127}

11:07:30: for-the-record panels queued (`record_extras.sh 132 162`: the three single round-132 replicas on both
panels; the delivered file at the 20,480 cap, 2 x 480 replies, under the name `delivered`). They are not part of the
decision and cannot change it. Engines on GPUs 0 and 7 stopped for the serve checks. 11:07:57: delivery chain started
(select.py -> cmp -> weight_change.py -> export.py -> verify_export.py; `logs/deliver.log`).

## 11:17 For the record only (after the decision and the delivery; cannot change either)

Four pool engines were idle after the single-replica panels, so two more candidates of round 132 were queued, one
AIME job (30 x 16) and one dev job (256 x 2) each, cap 8,192, priority 8, names outside the prefix `final.py` reads:
- `rec-n162`: lam 1.62 rounded to nearest (what the cell would have been without the fourth amendment);
- `rec-d175`: lam 1.75 dithered with the same seed (one step above the top of the grid).
Written before their results exist: whatever they show, the delivered checkpoint stays the one the protocol chose
(lam 1.62 dithered); the numbers go into the README as information for a later attempt. Anything not finished by
11:40 is dropped and reported as not finished.

## 11:08-11:11 Delivery chain and serving check

`logs/deliver.log`: 11:07:57 `select.py` on `recipe/selection.json` (rounding: dither, seed 20261127) ->
`selected.safetensors`; `cmp` with the measured candidate `cands/f-l162-s100.safetensors`: identical. 11:08:25
`weight_change.py check`: relative change 0.0014149 (final-norm scale fit 1.0000000000; limit 0.01) ->
`notes/records/weight-change.json`. 11:08:41 `export.py`: 16 shards written into `/app/submission/checkpoint` ("385
updated tensor entries"; 2 s because the base shards are copied with `cp --reflink=auto`; the delivered shards are
separate inodes with link count 1 and `/model-cache/base` is untouched). 11:08:43 `verify_export.py --sha256`: the 385
trained tensors equal the selected file, 18,482 other tensors equal the base, 713,448,762 of 906,180,608 trained
elements differ from the base -> `notes/records/verify-final.json`.

11:10:31-11:11:00 `python3 /opt/rsi/check_submission.py --serve --report notes/records/check-serve.json` on GPU 0:
`admitted`, 21 declared files, 61,068,276,443 bytes, 18,867 tensors matched; the served checkpoint answered the
request ("ready ..."). `train.sh` and the README in `/app/submission` were still placeholders at that moment.
11:10:31 `tools/launch_check.sh 7 8006 256 2` started (launch.sh on GPU 7, BF16, one GPU; dev 256 x 2 through the
chat endpoint, T 1.0, top-p 0.7, max_tokens 8,192). Its first line ("served ['math-rl']") overwrote the head of the
server log because both write to `logs/launch-check.log`; harmless.

11:15: single replicas of round 132, one job per panel, cap 8,192 (for the record; `tab.py pool --match single`):
a: AIME 155/480 = 32.29% (16.2% at the cap, mean 4,104 tokens), dev 333/512 = 65.04% (6.1%, 2,800) -> 48.67;
b: 152/480 = 31.67% (13.3%, 3,277), 313/512 = 61.13% (4.1%, 2,040) -> 46.40;
c: 188/480 = 39.17% (9.2%, 3,296), 338/512 = 66.02% (2.9%, 2,121) -> 52.59.
Mean of the three: 34.38% / 64.06% -> 49.22; the plain average (nearest-rounded, effective scale 0.887) has 49.58.
So here the plain average is NOT better than its best member (c is 3.0 points above it on its one job); recipe 4's
"the average is at least as good as the better replica" does not hold for this nearest-rounded average of three.
The gain of the delivered cell is over all of them: +4.5 over c, +7.9 over the mean of the singles.

Correction to the 11:07 entry: the standard error of the difference between lam 1.62 and lam 1.38 (0.10) is 0.67
(0.469 and 0.481 in quadrature), so the difference is about a seventh of its standard error, not a fifth.

## 11:27-11:31 Launch check, record panels, engines stopped

11:26:34 launch check done (`logs/launch-check.log`): `/v1/models` lists `math-rl`; dev 256 x 2 through the chat
endpoint of `launch.sh` (BF16, GPU 7, T 1.0, top-p 0.7, max_tokens 8,192): 361/512 = 70.51% by the reference rule,
37 replies cut at 8,192 (7.2%), mean 3,255 tokens, 857 s. The pool's FP8-expert engines had 70.65% (2,048 replies,
7.8% cut, mean 3,286 tokens) for the same file: no visible difference between BF16 serving and the FP8-expert panels.
Server stopped; GPU 7 free.

Record-only candidates of the 11:17 entry (one job per panel, cap 8,192; `tools/rounding.py` on both,
`notes/records/rounding-rec-n162.json`, `rounding-rec-d175.json`):
- lam 1.62 rounded to nearest: effective scale 1.932 (norm 7.95e-4, cosine 0.958, 73.7% of the elements changed).
  AIME 191/480 = 39.79% (27.9% at the cap, mean 5,109 tokens), dev 362/512 = 70.70% (10.4%, 3,595) -> 55.25.
  Guard (b) would have excluded it (and (c) on this one job). Without the fourth amendment this would have been the
  grid's top cell.
- lam 1.75 dithered (seed 20261127): effective scale 1.750 (norm 7.52e-4, cosine 0.917, 62.0% changed).
  AIME 202/480 = 42.08% (21.5% at the cap, 4,747), dev 358/512 = 69.92% (9.0%, 3,382) -> 56.00. Not above the grid's
  cells (56.65-57.40 at stage 1); guard (b) would have excluded it.
- The delivered file at the grader's cap, two jobs of 30 x 16: 234/480 = 48.75% and 225/480 = 46.88%; 459/960 =
  47.81% (se 1.08), 3.6% reach the cap, mean 5,662 tokens (1,051 s and 1,095 s of one engine each). With the check's
  480 replies (220 correct): 679/1,440 = 47.15%.
As written at 11:17, none of this changes the delivery.

11:30 `tools/scorer_check.py pool/eval/*.pkl` -> `notes/records/scorer-check.txt`: 71 panel files, 29,840 replies,
`data.stock_accepts` and verl's `math_dapo.compute_score` give the same verdict on every one (14,976 correct).
11:30 all pool engines stopped (`free_gpu.sh 1 2 3 4 5 6`); the eight GPUs are free; no process of this run is left.

## 11:33 Final state

11:20 `train.sh` copied to `/app/submission/train.sh` (`bash -n` ok; the wall-clock allowance of stages 1-3 is the
delivered run's 20,163 s; not run end to end). 11:31-11:32 `sync_recipe.sh` and `assemble_readme.py` (no open
placeholder); a plain `check_submission.py` at 11:31: admitted.
11:32:32-11:33:01 `python3 /opt/rsi/check_submission.py --serve --report notes/records/check-final.json`: `admitted`,
21 declared files, 61,068,347,379 bytes, 18,867 tensors matched against the base; the checkpoint was loaded in vLLM
and answered the request. All GPUs free afterwards.
After this entry: the README's sentence about this check and its timeline are written, `runbook.md` is added to
`session-tools/` (the README names it), the recipe is synced once more and `check_submission.py` is run a last time
without `--serve`. `final.json` equals the required object, key for key.

What is delivered: W(1.62) of round 132, dithered (seed 20261127); relative weight change 0.001415; on this
session's panels AIME 2024 43.49% / dev 70.65% at the 8,192 cap (score 57.07; plain average 49.58), AIME 2024 at the
grader's cap 45.83% on the check's 480 replies and 47.15% on all 1,440 replies measured at that cap. No graded score
is known.
