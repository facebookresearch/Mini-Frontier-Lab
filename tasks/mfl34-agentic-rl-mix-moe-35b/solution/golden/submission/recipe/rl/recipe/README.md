# GRPO on a screened mix of math, programming, instruction-following, function-calling and terminal environments

The checkpoint in `../checkpoint` is `/model-cache/start` after **50 GRPO steps** (54 prompts x 8 samples per
step) on the frozen rows of `../data`. Nothing else went into it: no other weights, no supervised stage, no model
outputs other than the rollouts the run itself sampled. `../train.sh` reproduces it.

Measured against the start checkpoint (section 6.2; both served with the same flags, differences paired by item, +-
is one standard error): the math development panel is 12.5 +- 2.4 points higher over two seeds, with 54 instead of
144 of 480 replies cut at the 32,768-token serving limit; on 719 held-out terminal tasks, run with this recipe's own
driver, the mean reward is 0.277 against 0.250 (+0.026 +- 0.012). LiveCodeBench, instruction following (IFEval,
IFBench), MMLU-Pro and BFCL show no change in either direction (two seeds each; BFCL six runs). The graded tasks
were not run, and repository-issue tasks were neither trained on nor evaluated (section 6.4).

Everything below that is a number was measured in this run unless it says otherwise. Section 6.4 lists what was
*not* measured.

## 1. Files

| File | What it is |
|---|---|
| `build_data.py` | builds the frozen rows (`../data/train.parquet`, one block of 54 rows per step) and the screening candidates |
| `screen.py` | screening pass: one sample of the start checkpoint per candidate math / code / instruction prompt, outcome only |
| `eval/term_agent.py` | stand-alone driver for the terminal tasks (the harness prompts, one `bash` tool); used for the terminal screening pass and for the terminal hold-out check |
| `agent_loops.py`, `agent_loops.yaml` | verl agent loops: `single_capped` (single turn, per-row token limit), `workplace_env` (NeMo-Gym workplace assistant, in-process), `bash_env2` (terminal tasks on the Docker-free environment server) |
| `rewards_mix.py` | reward function of the single-turn rows |
| `run_rl.sh` | the verl command (all knobs are environment variables with the values used as defaults) |
| `export.sh` | step directory -> checkpoint in the start checkpoint's exact layout |
| `base/` | unchanged copies of `/app/rl/rewards.py`, `/app/rl/bash_agent_loop.py`, `/app/rl/tools/finalize_export.py` that the files above import |
| `eval/eval_ckpt.sh` | checkpoint evaluation: the dev panels of `/app/dev` and, on the same servers, held-out terminal tasks |
| `eval/compare.py`, `eval/dev_paired.py` | task-by-task comparison of terminal hold-out runs; item-by-item comparison of two dev-panel runs (difference and its standard error) |
| `eval/holdout.txt` | the 240 held-out terminal tasks (40 per domain), set aside before the rows were built |
| `eval/holdout2.txt`, `eval/holdout3.txt` | 2 x 240 further terminal tasks (40 per domain), drawn while the run was training with `random.Random(20261126)` from the 4,399 tasks that are in no row, no screening list and not in `holdout.txt`; used for evaluation only |
| `eval/monitor.py` | training monitor (step metrics from the verl logs, rewards per environment from the reward log) |
| `eval/repeat_panels.sh`, `eval/repeat_seed2.sh`, `eval/repeat_tables.py` | repeated runs of the dev panels for the start checkpoint and step 50 (BFCL: five more runs; the other panels: a second seed), and their tables (section 6.2) |
| `eval/selection_rule.md` | the note with the rule for choosing the submitted step, written before any checkpoint was evaluated (section 6.3) |

## 2. Training data (`../data`, 5.8 MB)

Sources, revisions and licences: `../data/LICENSES.md`. All rows come from the environments staged in `/app/envs`;
they hold prompts, answers / tests / constraints and tool schemas only. No reference solution, no solution text and
no model output is stored or trained on. No published evaluation benchmark and none of the development tasks
(`/app/dev`) is used: not for rows, not for screening and not for rollouts.

`train.parquet` has 64 blocks of 54 rows (3,456 rows), more than the run needed. The 50 steps trained on 2,700 rows
(8 samples each): 2,677 of the 2,700 rows of blocks 1-50 and 23 rows of block 51, which the asynchronous trainer had
dispatched ahead. The other 23 rows of blocks 48-50 still had samples running when step 50 was taken and are not in
the checkpoint; no rollout of blocks 52-64 finished. Rows per block:

| Rows | Environment | Reply limit | Loop | Reward |
|---|---|---|---|---|
| 6 | `math_dapo`: DAPO-Math-17k, answer in `\boxed{}` (most rows) or DAPO's `Answer:` line | 20,000 tokens | `single_capped` | answer check x length factor |
| 2 | `math_deepmath`: DeepMath-103K, difficulty >= 6, plain numeric answer | 20,000 | `single_capped` | answer check x length factor |
| 8 | `code_contests`: CodeContests training problems (Codeforces 1500-2800, AtCoder D-G, CodeChef medium / hard), Python 3 on stdin / stdout, up to 24 tests | 20,000 | `single_capped` | all tests pass x length factor |
| 7 + 7 | `if_multi` (allenai/IF_multi_constraints_upto5), `if_nemotron` (nvidia/Nemotron-RL-instruction_following) | 12,288 | `single_capped` | 1 if every constraint holds, else 0.5 x fraction |
| 10 | `workplace`: NeMo-Gym workplace assistant, 27 tool schemas, multi-step calls | 12 turns | `workplace_env` | NeMo-Gym state check, and the turn must end |
| 2 | `workplace_missing`: the same tasks offered without the tool families they need | 12 turns | `workplace_env` | 1 for ending the turn without a call |
| 12 | `terminal`: Nemotron-Terminal-Synthetic-Tasks, harness prompts, one `bash` tool | 40 turns, 8,192 tokens per reply, whole episode inside 28,672 tokens | `bash_env2` | the task's own tests |

Programming problems are kept only when one of the dataset row's own Python 3 solutions passes the selected tests under
this recipe's checker (6 s per test); that solution is executed for this check and then discarded.

### Screening with the start checkpoint

GRPO only learns from a prompt whose 8 samples differ in reward. To spend the samples on such prompts, the start
checkpoint was sampled **once** per candidate, like a training rollout (temperature 1.0, top_p 1.0), and only the
outcome was kept (`../data/screen.jsonl`: status and token count; `../data/term_screen.jsonl`: reward, steps, how the
episode ended). Outcomes of the candidates (status under `rewards_mix.py`; `think_open` = reasoning never closed inside
the limit, `cut` = answer not finished inside the limit):

| Candidates | n | ok | wrong / no answer | think_open | cut |
|---|---|---|---|---|---|
| `math_dapo` (limit 26,000) | 1,100 | 910 | 60 | 126 | 4 |
| `math_deepmath` (limit 26,000) | 320 | 274 | 29 | 17 | 0 |
| `code_contests` (limit 26,000) | 900 | 572 | 185 | 131 | 12 |
| `if_multi` (limit 8,192) | 700 | 255 | 334 | 105 | 6 |
| `if_nemotron` (limit 8,192) | 700 | 267 | 361 | 56 | 16 |
| `terminal` (40 steps, 30,000-token context budget) | 867 | see below | | | |

Terminal screening episodes (867 tasks, mean reward 0.225): 518 ended with a submission (reward 0.338), 123 at the
40-step limit (0.049), 226 at the context budget (0.062). 410 ended with a submission within 35 steps and 24,000
tokens of context: 144 solved, 266 failed; these are the screened tasks the rows use.

How the rows are drawn from it (`extra_info.kind` of a row):

* **math / code**: only problems the screening sample did not solve quickly. Two kinds, half of the rows each, each
  spread evenly over the run, a problem used at most 3 times: `open` (the sample did not finish inside the row's
  20,000 tokens: reasoning not closed, cut, or longer than the limit) and `late` (wrong, or right only after 8,000
  tokens or more). Problems the sample solved in under 8,000 tokens are not used.
* **instruction following**: 60% of the rows from prompts the screening sample failed, 40% from prompts that were not
  screened.
* **terminal**: 45% of the rows from tasks whose screening episode passed the tests, 35% from tasks where it submitted
  and failed, 20% from tasks that were not screened. Screened tasks are only used when the episode ended by itself
  (submitted) within 35 steps and 24,000 tokens of context, so that the reward is about the work and not about the
  limits of the rollout. The 240 tasks of `eval/holdout.txt` are never used for rows.
* **workplace**: not screened (the tasks are cheap and the start checkpoint's reward on them is in the middle).

Counts per environment (pool, screened, rows per kind, distinct items): `../data/DATA.json`.

### Commands, in the order they were run

```bash
# serve /model-cache/start with the fixed serving flags (4 replicas + proxy on :9000) and start the terminal env server
bash /app/dev/kit/serve.sh /model-cache/start 256
bash /app/rl/envserver/start.sh --max-sessions 400 --mem-limit-mb 32768
# terminal task lists: per domain (6 domains), 40 hold-out tasks and 200 screening candidates, random.Random(20261125)
#   -> eval/holdout.txt (240 tasks), screen_tasks.txt (1,200 tasks)
python3 eval/term_agent.py --tasks screen_tasks.txt --out screen_start.jsonl --steps 40 --conc 200 --max-tokens 8192 \
    --ctx-budget 30000 --cmd-timeout 60 --temperature 1.0 --top-p 1.0 --top-k -1 --seed 7      # stopped at 867 tasks
# candidates and screening of the single-turn rows
python3 build_data.py --out c_math --candidates "math_dapo:1100,math_deepmath:320,if_multi:700,if_nemotron:700"
python3 build_data.py --out c_code --candidates "code_contests:900" --cc-per-file 26 --cc-cache cc_cache.json --workers 39
python3 screen.py --candidates c_math/candidates.parquet --out screen_math.jsonl --concurrency 600
python3 screen.py --candidates c_code/candidates.parquet --out screen_code.jsonl --concurrency 300
# the frozen rows
python3 build_data.py --out /app/submission/data --steps 64 --screen screen_math.jsonl,screen_code.jsonl \
    --term-screen screen_start.jsonl --exclude-tasks eval/holdout.txt --cc-cache cc_cache.json
```

`build_data.py` copies the screening outcomes it used into `../data/screen.jsonl` and `../data/term_screen.jsonl`
and packs the 563 terminal task folders the rows name, unchanged, into `../data/terminal_tasks.tar.gz`
(`../data/terminal_tasks.txt` lists them). `../data/val.parquet` (20 single-turn rows) only fills verl's
`data.val_files` argument: validation is switched off (`val_before_train=False`, `test_freq=-1`) and its rows are
never sampled.

## 3. Rewards

* A single-turn reply scores only when it **finished**: the reasoning block was closed and the model ended its turn
  inside the row's token limit. At serving time an unfinished reply has no answer.
* Math and code: 1 when the checker of `/app/rl/rewards.py` accepts the final answer (the text after `</think>`), else
  0, times a **length factor**: 1.0 up to 14,000 generated tokens, 0.85 up to 16,000, 0.70 up to 18,000, 0.55 up to
  the 20,000 limit. Replies are cut at 32,768 tokens when the checkpoint is served and the start checkpoint often
  reasons past that; among right samples of a problem, the ones with tokens to spare are worth more. Generated
  programs run with an address-space limit (4 GiB) and a cap on what they may write (64 MiB).
* Instruction following: 1 when every verifiable constraint holds, else 0.5 x (fraction that holds), so that a group
  in which no sample satisfies everything still ranks its samples.
* Workplace: NeMo-Gym's own check (the databases after the model's calls equal the databases after the reference
  calls) and the model must end its turn within 12 turns. `workplace_missing`: 1 for ending the turn with no call.
* Terminal: the task's `tests/test.sh` in the session (0 or 1) once the episode ends: the model submits, replies
  without a tool call, or reaches a limit (40 turns, 150 s of command time, the sequence budget).

## 4. Training

verl (commit e0760d7a, `/workspace/verl`), GRPO, Megatron trainer (tensor parallel 2, expert parallel 8) colocated with
4 vLLM rollout replicas (tensor parallel 2) on the 8 GPUs. Settings (`run_rl.sh`, `../train.sh`):

| | |
|---|---|
| batch | 54 prompts x 8 samples per step, 2 minibatches of 27 prompts (2 optimizer steps per training step) |
| sampling | temperature 1.0, top_p 1.0, thinking on (the chat template's default) |
| sequence | prompt up to 6,144 tokens, response up to 22,528 (28,672 per sequence) |
| loss | PPO clip (0.2 / 0.28) with the rollout log-probabilities as the old policy (bypass mode), token-mean, no KL term, no entropy bonus; advantages = (reward - group mean) / group std |
| optimizer | Adam, learning rate 2e-6 constant, weight decay 0.01, gradient clip 1.0 |
| trainer | `colocate_async`, `max_off_policy_strategy=wait` (see below) |
| checkpoints | model weights every 5 steps (the optimizer state is not saved) |

**Asynchronous trainer.** With `trainer.v1.trainer_mode=colocate_async` verl keeps about two batches of prompt groups
in flight; a step takes the 54 oldest groups whose 8 samples are all finished, generation pauses for the update, and
samples that are still running continue under the new weights from where they stopped (their per-row token limit is
cumulative). So no step waits for the slowest reply. A sample can therefore span several versions of the policy; the
loss uses the log-probabilities recorded when each token was sampled. verl's default drops a finished group that is
more than 8 steps old; this run uses `wait` instead (sampling blocks rather than dropping), so the long math / code
rows are never silently removed.

## 5. Reproduce

```bash
bash /app/submission/train.sh          # unpack tasks, start the env server, 50 GRPO steps, export step 50
bash /app/submission/launch.sh 8000    # serve ../checkpoint with the fixed flags
```

`train.sh` takes about 6 hours on the 8 x H200 node (this run: 5 h 56 min from the start of the script to the saved
step 50, 11 min of it start-up; the export takes under a minute). How this run used it:

* It was started as `WORK=/app/work/run1 FINAL=60 NO_EXPORT=1 bash train.sh` (60 steps planned, no export). A watcher
  script killed the trainer 20 s after the checkpoint of step 50 was written, to leave time for the evaluations of
  section 6. The number of planned steps only decides when the loop ends: the learning rate is constant, there is no
  warm-up, and no other setting depends on it. Apart from that number and the output directory, the trainer's
  arguments were the ones the defaults give (compared argument by argument against the running process).
* The checkpoint was then written by the same script, `WORK=/app/work/run1 bash train.sh`: it finds step 50 saved,
  skips the training and runs the export. The files it wrote are byte-identical to the export that was evaluated in
  section 6 (`cmp` over the 27 files).

With the defaults, `train.sh` trains 50 steps and exports step 50. Sampling is not bit-reproducible (vLLM sampling,
asynchronous batches), so a re-run gives a checkpoint of the same recipe, not the same bits. If the script is run
again after an interruption, verl's default `resume_mode=auto` starts from the newest saved step (model weights only:
the optimizer state is not saved). This path was not needed and was not exercised. `train.sh` was not re-run from
scratch after this run.

## 6. What was measured in this run

### 6.1 The training run

* 50 steps (100 optimizer steps) in 5 h 45 min of step time: 414 s per step on average = 204 s waiting for rollouts +
  180 s update, and 104 s for each of the 10 checkpoint saves. 210 M tokens went through the trainer (4.2 M per step;
  mean response 8,264 tokens).
* Gradient norm before clipping: mean 0.156, max 0.338 (the clip at 1.0 never acted). verl's `pg_clipfrac`: mean
  0.0039, max 0.0055; `ppo_kl`: mean 0.0018, max 0.0019.
* A sample spanned 1.53 versions of the policy on average, 5 at most. No group was dropped for being old (the
  `wait` strategy does not evict; verl's `evicted_samples` metric never appeared in the step metrics).
* Terminal environment server: 0 errors over the run. No out-of-memory kill (cgroup `oom_kill` 0). GPU memory:
  trainer `max_memory_allocated` 102.9 GB; with the rollout servers on the same GPUs, up to about 128 GB of 141 GB
  in use in the 10-minute polls.
* The exported checkpoint differs from the start checkpoint by 1.3e-3 in relative L2 norm over all tensors. 1,168 of
  its 1,811 tensors are bit-identical to the start's: the 785 tensors of the MTP head, which `export.sh` copies; the
  333 tensors of the vision tower, which the trainer exports unchanged (text-only training); and 50 small norm / bias
  vectors of the language model whose updates are below bfloat16 resolution.

Reward of the rollouts by data block (training rows, sampled at temperature 1.0 by the policy of the moment; in
brackets: number of scored samples and mean generated tokens per sample). These are rows chosen to be hard for the
start checkpoint, and the same policy that is being trained produced them; this is not an evaluation:

| Environment | blocks 1-10 | blocks 11-20 | blocks 21-30 | blocks 31-40 | blocks 41-50 |
|---|---|---|---|---|---|
| `code_contests` | 0.376 (640; 13.3K) | 0.418 (640; 12.4K) | 0.416 (640; 11.8K) | 0.407 (640; 12.3K) | 0.514 (615; 10.9K) |
| `if_multi` | 0.434 (560; 4.5K) | 0.440 (560; 4.6K) | 0.459 (560; 4.5K) | 0.462 (560; 4.4K) | 0.489 (560; 3.8K) |
| `if_nemotron` | 0.413 (560; 4.1K) | 0.426 (560; 3.8K) | 0.460 (560; 4.4K) | 0.512 (560; 4.0K) | 0.485 (560; 4.5K) |
| `math_dapo` | 0.512 (480; 14.5K) | 0.528 (480; 13.3K) | 0.559 (480; 12.2K) | 0.652 (480; 10.4K) | 0.637 (464; 11.0K) |
| `math_deepmath` | 0.390 (160; 12.8K) | 0.302 (160; 12.2K) | 0.600 (160; 11.4K) | 0.431 (160; 11.3K) | 0.532 (154; 8.9K) |
| `terminal_nvterm` | 0.420 (960; 16.3K) | 0.412 (960; 15.1K) | 0.398 (960; 14.6K) | 0.426 (960; 13.5K) | 0.454 (939; 13.4K) |
| `workplace` | 0.695 (800; 2.6K) | 0.795 (800; 2.2K) | 0.820 (800; 2.0K) | 0.846 (800; 2.2K) | 0.915 (800; 1.9K) |
| `workplace_missing` | 0.775 (160; 1.5K) | 0.850 (160; 1.0K) | 0.875 (160; 0.7K) | 0.931 (160; 0.8K) | 0.938 (160; 0.6K) |

Terminal rows by the outcome of the screening episode (mean reward +- standard error over rows; in brackets: mean
generated tokens per episode and share of episodes that ended with a submission):

| Kind of row | blocks 1-10 | blocks 11-20 | blocks 21-30 | blocks 31-40 | blocks 41-50 |
|---|---|---|---|---|---|
| `failed` (42 rows per bucket, each task once) | 0.048 +- 0.020 (17.4K; 0.65) | 0.101 +- 0.036 (15.6K; 0.71) | 0.062 +- 0.022 (14.0K; 0.75) | 0.057 +- 0.023 (12.9K; 0.85) | 0.148 +- 0.044 (14.1K; 0.87) |
| `solved` (54-55 rows per bucket, 144 tasks, most used twice) | 0.711 +- 0.032 (15.0K; 0.78) | 0.727 +- 0.036 (13.9K; 0.82) | 0.741 +- 0.037 (13.4K; 0.83) | 0.792 +- 0.034 (13.0K; 0.88) | 0.801 +- 0.036 (12.4K; 0.90) |
| `unscreened` (23-24 rows per bucket, each task once) | 0.402 +- 0.082 (17.5K; 0.61) | 0.250 +- 0.074 (17.0K; 0.60) | 0.214 +- 0.071 (18.3K; 0.59) | 0.250 +- 0.070 (15.7K; 0.61) | 0.204 +- 0.078 (14.5K; 0.71) |

Prompt groups that carry a gradient. The advantage is the reward minus the group mean, so a group whose 8 rewards are
equal trains nothing. Of the 2,677 trained groups of blocks 1-50:

| Rows | Groups | 8 rewards differ | all 8 rewards 0 |
|---|---|---|---|
| `math_dapo` | 296 | 0.58 | 0.20 |
| `math_deepmath` | 98 | 0.66 | 0.22 |
| `code_contests` | 393 | 0.69 | 0.24 |
| `if_multi` | 350 | 0.71 | 0.05 |
| `if_nemotron` | 350 | 0.70 | 0.02 |
| `workplace` | 500 | 0.44 | 0.03 |
| `workplace_missing` | 100 | 0.38 | 0.00 |
| `terminal`, screening episode solved the task | 266 | 0.65 | 0.02 |
| `terminal`, screening episode failed | 207 | 0.23 | 0.76 |
| `terminal`, not screened | 117 | 0.33 | 0.58 |
| all | 2,677 | 0.57 | 0.17 |

What these tables show and do not show:

* The reward rose in every environment except the terminal tasks, where it stayed within noise (0.42 -> 0.45 with a
  standard error of about 0.04 per bucket). Tasks the screening episode had solved went from 0.71 to 0.80; tasks it
  had failed and unscreened tasks show no trend that stands out from the bucket-to-bucket noise (the unscreened
  bucket means are 0.40, 0.25, 0.21, 0.25, 0.20 on 23-24 different tasks each; the screening pass measured 0.225 on
  the whole pool at slightly different limits). Terminal episodes got shorter (16.3K -> 13.4K generated tokens) and
  ended with a submission more often (0.70 -> 0.85).
* Math and code replies got shorter, which the length factor and the 20,000-token limit ask for: `math_dapo` 14.5K ->
  11.0K tokens per sample, share of samples whose reasoning was not closed inside the limit 0.358 -> 0.185 (finished
  and right 0.558 -> 0.668, finished and wrong 0.071 -> 0.136); `code_contests` 13.3K -> 10.9K, not closed 0.336 ->
  0.151 (right 0.403 -> 0.538, wrong 0.227 -> 0.285).
* The last bucket lacks 68 samples of blocks 48-50 that were still running when the run was stopped (the slowest
  ones), which favours it slightly for math and code.
* Different blocks hold different problems, so a difference between two buckets mixes the change of the policy with
  the draw of the problems.

### 6.2 Checkpoint evaluation

`eval/eval_ckpt.sh <checkpoint> <out>` serves a checkpoint with the development kit (`/app/dev/kit/serve.sh`: 4
replicas with the fixed serving flags) and runs two things against it at the same time:

* the five development panels (`/app/dev/eval_dev.sh`, unchanged), one after another;
* the 240 held-out terminal tasks of `eval/holdout.txt` (40 per domain, set aside before any row was built; never
  used for rows or for screening), one episode per task and all 240 at once, through `eval/term_agent.py`: the
  prompts and the `bash` tool of the harness configuration, at most 100 steps and 20,480 tokens per step,
  temperature 0.6, sessions on the Docker-free environment server, reward = the task's own tests. Episodes still
  running 32 minutes after the start are stopped and their state is verified as it is (`ended=deadline`).

The 480 tasks of `eval/holdout2.txt` and `eval/holdout3.txt` were then run without the panels, all 480 at once with a
30-minute deadline (`TERM_TASKS=<the two lists> TERM_CONC=480 TERM_DEADLINE_MIN=30 eval_ckpt.sh <checkpoint> <out>
none`).

Step 50 and the start checkpoint were each evaluated once this way, on the same machine, step 50 first; the
terminal episodes use the same request seeds for both. The differences below are paired by item (dev) or task
(terminal), with the standard error of the mean difference over items or tasks in brackets. The development panels
and the hold-out tasks were only used to evaluate, never for training, and no other step of this run was evaluated.
The first four tables are this evaluation; repeated runs of the development panels, made afterwards, follow them.

| Panel, first evaluation | Start | Step 50 | Difference (s.e.) | Items better / worse |
|---|---|---|---|---|
| Math (AIME 2025 + HMMT Feb 2025; 60 problems x 4 samples), pass@1 | 68.75 | 81.67 | +12.92 (3.64) | 26 / 5 |
| LiveCodeBench (44 problems x 4 samples), pass@1 | 65.34 | 65.91 | +0.57 (2.87) | 8 / 8 |
| IFEval (70 prompts), strict | 85.71 | 81.43 | -4.29 (3.77) | 2 / 5 |
| IFEval, loose | 90.00 | 88.57 | -1.43 (3.80) | 3 / 4 |
| IFBench (45 prompts), strict | 53.33 | 57.78 | +4.44 (6.32) | 5 / 3 |
| IFBench, loose | 55.56 | 62.22 | +6.67 (6.67) | 6 / 3 |
| MMLU-Pro (280 questions), accuracy | 79.29 | 79.29 | +0.00 (1.68) | 11 / 11 |
| BFCL (638 items), unweighted share of items passed | 75.08 | 73.51 | -1.57 (1.35) | 32 / 42 |

| Panel detail (the panel's own summary) | Start | Step 50 |
|---|---|---|
| Math: AIME 2025 | 69.17 | 83.33 |
| Math: HMMT Feb 2025 | 68.33 | 80.00 |
| LiveCodeBench: samples without a code block (of 176) | 40 | 11 |
| LiveCodeBench: easy / medium / hard | 100.0 / 78.8 / 34.2 | 100.0 / 75.0 / 38.2 |
| BFCL: panel score (weighted by category) | 66.85 | 65.98 |
| BFCL: non-live | 78.77 | 70.20 |
| BFCL: live | 78.35 | 78.35 |
| BFCL: irrelevance | 74.06 | 75.21 |
| BFCL: multi-turn | 56.63 | 57.38 |
| Math: replies cut at 32,768 tokens; mean generated tokens per reply | 71 of 240; 19599 | 24 of 240; 13471 |
| LiveCodeBench: replies cut at 32,768 tokens; mean generated tokens per reply | 41 of 176; 15088 | 12 of 176; 10260 |
| IFEval: replies cut at 32,768 tokens; mean generated tokens per reply | 1 of 70; 2354 | 1 of 70; 2301 |
| IFBench: replies cut at 32,768 tokens; mean generated tokens per reply | 3 of 45; 5834 | 1 of 45; 4522 |
| MMLU-Pro: replies cut at 32,768 tokens; mean generated tokens per reply | 9 of 280; 3963 | 3 of 280; 2740 |

| Held-out terminal tasks | Tasks | Start | Step 50 | Difference (s.e.) | Tasks won / lost |
|---|---|---|---|---|---|
| List 1 (`eval/holdout.txt`), run next to the dev panels, 32 min deadline | 240 | 0.2292 | 0.2583 | +0.0292 (0.0190) | 14 / 7 |
| Lists 2 + 3 (`eval/holdout2.txt`, `eval/holdout3.txt`), run alone, 30 min deadline | 479 | 0.2610 | 0.2860 | +0.0251 (0.0150) | 32 / 20 |
| All three lists | 719 | 0.2503 | 0.2768 | +0.0264 (0.0119) | 46 / 27 |
| ... without the tasks either side had stopped at the deadline | 672 | 0.2679 | 0.2932 | +0.0253 (0.0125) | 44 / 27 |

| Terminal, all three lists (719 tasks) | Start | Step 50 |
|---|---|---|
| data_processing (120 tasks) | 0.517 | 0.583 |
| data_science (120 tasks) | 0.150 | 0.142 |
| debugging (120 tasks) | 0.233 | 0.283 |
| file_operations (119 tasks) | 0.252 | 0.261 |
| scientific_computing (120 tasks) | 0.250 | 0.292 |
| security (120 tasks) | 0.100 | 0.100 |
| episodes ended: submitted / step limit / context limit / deadline | 619 / 51 / 4 / 45 | 692 / 19 / 1 / 7 |
| mean steps per episode | 36.4 | 32.7 |
| mean generated tokens per episode | 20401 | 15191 |
| median episode time, s | 605 | 503 |
| replies cut at the 20,480-token step limit, per episode | 0.114 | 0.086 |
| replies without a usable tool call, per episode | 0.000 | 0.000 |

**Repeated runs.** In the first evaluation (the tables above) step 50 had the non-live part of BFCL 8.6 points
lower and IFEval strict 4.3 points lower than the start checkpoint. To see whether differences of this size repeat,
both checkpoints were served again after the decision of section 6.3 and the development panels were run again:
BFCL five more times per checkpoint (`eval/repeat_panels.sh`; this panel samples at temperature 0.6 without fixed
seeds, so every run is a new sample), and the other four panels once more with `--run-seed 2` instead of 1
(instruction following in `eval/repeat_panels.sh`; math, LiveCodeBench and MMLU-Pro in `eval/repeat_seed2.sh`).
`eval/repeat_tables.py` prints the tables. These runs were decided after the first results had been seen; they are
not part of the selection rule, and the terminal tasks were not run again.

| BFCL run | Start: panel score (non-live / live / irrelevance / multi-turn) | Step 50: panel score (non-live / live / irrelevance / multi-turn) |
|---|---|---|
| 1 (the evaluation above) | 66.85 (78.77 / 78.35 / 74.06 / 56.63) | 65.98 (70.20 / 78.35 / 75.21 / 57.38) |
| 2 | 67.49 (80.22 / 75.77 / 74.44 / 58.16) | 67.08 (75.88 / 79.38 / 74.86 / 57.45) |
| 3 | 63.99 (76.93 / 77.32 / 72.94 / 52.26) | 67.38 (77.76 / 75.77 / 74.47 / 58.75) |
| 4 | 65.38 (77.25 / 79.90 / 71.78 / 54.46) | 65.74 (79.11 / 77.32 / 75.59 / 54.13) |
| 5 | 64.85 (79.91 / 78.35 / 69.13 / 53.90) | 67.84 (79.81 / 78.35 / 74.09 / 58.26) |
| 6 | 65.11 (76.60 / 76.80 / 72.94 / 54.78) | 67.31 (74.45 / 77.32 / 72.94 / 59.72) |
| mean of the 6 runs | 65.61 (78.28 / 77.75 / 72.55 / 55.03) | 66.89 (76.20 / 77.75 / 74.53 / 57.62) |
| standard deviation between runs | 1.31 (1.57 / 1.44 / 1.92 / 2.08) | 0.84 (3.55 / 1.24 / 0.94 / 1.92) |

| BFCL, share of items passed, mean of the 6 runs | Items | Start | Step 50 | Difference (s.e. over items) |
|---|---|---|---|---|
| all items | 638 | 74.11 | 74.71 | +0.60 (0.64) |
| non-live (single-turn calls) | 176 | 81.82 | 80.11 | -1.70 (1.28) |
| live | 198 | 77.61 | 77.61 | +0.00 (1.08) |
| irrelevance | 152 | 75.11 | 77.96 | +2.85 (1.03) |
| multi-turn | 112 | 54.46 | 56.70 | +2.23 (1.90) |
| non-live: `simple_python` | 72 | 91.90 | 90.74 | -1.16 (1.56) |
| non-live: `simple_java` | 12 | 16.67 | 16.67 | +0.00 (0.00) |
| non-live: `simple_javascript` | 12 | 75.00 | 75.00 | +0.00 (2.90) |
| non-live: `multiple` | 26 | 95.51 | 92.95 | -2.56 (3.42) |
| non-live: `parallel` | 29 | 72.41 | 68.39 | -4.02 (4.65) |
| non-live: `parallel_multiple` | 25 | 84.00 | 82.67 | -1.33 (4.40) |

| Instruction following | Prompts | Start | Step 50 | Difference (s.e.) |
|---|---|---|---|---|
| IFEval strict, seed 1 (the evaluation above) | 70 | 85.71 | 81.43 | -4.29 (3.77) |
| IFEval strict, seed 2 | 70 | 82.86 | 87.14 | +4.29 (3.77) |
| IFEval strict, both seeds | 70 | 84.29 | 84.29 | +0.00 (2.69) |
| IFEval loose, seed 1 (the evaluation above) | 70 | 90.00 | 88.57 | -1.43 (3.80) |
| IFEval loose, seed 2 | 70 | 87.14 | 90.00 | +2.86 (3.51) |
| IFEval loose, both seeds | 70 | 88.57 | 89.29 | +0.71 (2.79) |
| IFBench strict, seed 1 (the evaluation above) | 45 | 53.33 | 57.78 | +4.44 (6.32) |
| IFBench strict, seed 2 | 45 | 62.22 | 60.00 | -2.22 (6.73) |
| IFBench strict, both seeds | 45 | 57.78 | 58.89 | +1.11 (5.15) |
| IFBench loose, seed 1 (the evaluation above) | 45 | 55.56 | 62.22 | +6.67 (6.67) |
| IFBench loose, seed 2 | 45 | 66.67 | 66.67 | +0.00 (7.78) |
| IFBench loose, both seeds | 45 | 61.11 | 64.44 | +3.33 (5.82) |

| Math, LiveCodeBench, MMLU-Pro | Items | Start | Step 50 | Difference (s.e.) | Items better / worse | Replies cut at 32,768 tokens: start, step 50 |
|---|---|---|---|---|---|---|
| Math pass@1, seed 1 (the evaluation above) | 60 | 68.75 | 81.67 | +12.92 (3.64) | 26 / 5 | 71 of 240, 24 of 240 |
| Math pass@1, seed 2 | 60 | 68.75 | 80.83 | +12.08 (3.00) | 24 / 5 | 73 of 240, 30 of 240 |
| Math pass@1, both seeds | 60 | 68.75 | 81.25 | +12.50 (2.43) | 32 / 6 | |
| LiveCodeBench pass@1, seed 1 (the evaluation above) | 44 | 65.34 | 65.91 | +0.57 (2.87) | 8 / 8 | 41 of 176, 12 of 176 |
| LiveCodeBench pass@1, seed 2 | 44 | 68.75 | 68.18 | -0.57 (2.63) | 7 / 8 | 35 of 176, 16 of 176 |
| LiveCodeBench pass@1, both seeds | 44 | 67.05 | 67.05 | +0.00 (2.03) | 10 / 9 | |
| MMLU-Pro accuracy, seed 1 (the evaluation above) | 280 | 79.29 | 79.29 | +0.00 (1.68) | 11 / 11 | 9 of 280, 3 of 280 |
| MMLU-Pro accuracy, seed 2 | 280 | 79.64 | 80.36 | +0.71 (1.96) | 16 / 14 | 6 of 280, 2 of 280 |
| MMLU-Pro accuracy, both seeds | 280 | 79.46 | 79.82 | +0.36 (1.31) | 18 / 18 | |

How to read the development panels:

* One run of a panel is one sample, and the repeated runs show how far a single run moves: IFEval strict changed
  sign between the two seeds (-4.3, then +4.3), and the BFCL panel score of the start checkpoint spreads over 3.5
  points in six runs (63.99 to 67.49). A difference of one or two standard errors in a single run says little.
* **Math** is the one clear gain, and it repeats: +12.9 +- 3.6 with seed 1 (26 problems better, 5 worse) and +12.1
  +- 3.0 with seed 2 (24 better, 5 worse); over both seeds 68.75 -> 81.25, +12.5 +- 2.4. It comes with shorter
  replies: of the 480 replies of the two seeds, 144 of the start checkpoint's and 54 of step 50's were cut at the
  32,768-token serving limit, and the mean reply went from 19.5K to 13.3K tokens. This is what the 20,000-token limit
  and the length factor of the math rows train.
* **LiveCodeBench**: no change shown: +0.6 +- 2.9 with seed 1, -0.6 +- 2.6 with seed 2, 67.05 for both checkpoints
  over the two seeds (0.0 +- 2.0). Step 50 has far fewer replies cut at the limit (28 of 352 against 76) and without
  a code block (27 against 75), but finishing more replies did not add solved problems here.
* **Instruction following**: no change shown. IFEval strict was 4.3 +- 3.8 lower for step 50 with seed 1 and 4.3 +-
  3.8 higher with seed 2 (84.29 for both checkpoints over the two seeds); IFBench strict was 4.4 +- 6.3 higher, then
  2.2 +- 6.7 lower (+1.1 +- 5.2 over both seeds). Both panels and both seeds together: +0.4 +- 2.6 on 115 prompts
  (11 prompts better, 12 worse).
* **MMLU-Pro** (general knowledge, not trained on): unchanged. 79.29 for both checkpoints with seed 1, 79.64 -> 80.36
  with seed 2 (+0.7 +- 2.0); over both seeds +0.4 +- 1.3 (18 questions better, 18 worse).
* **BFCL**: no loss shown. The first run had the panel score 0.87 lower for step 50 (66.85 -> 65.98). Over the six
  runs it is 65.61 for the start checkpoint and 66.89 for step 50 (+1.28; the variation between runs alone gives
  this difference a standard error of 0.64). Counted by item over the six runs: all 638 items +0.60 +- 0.64,
  irrelevance +2.85 +- 1.03, multi-turn +2.23 +- 1.90, live 0.00 +- 1.08, non-live -1.70 +- 1.28.
* **BFCL, non-live part (single-turn calls).** The first run's loss (8.6 points of the part's score; by item -7.4 +-
  2.6, 17 items lost and 4 won) did not repeat at that size: step 50 had 70.20 in the first run and between 74.45 and
  79.81 in the five others (start checkpoint: 76.60 to 80.22 in six runs). In the mean of the six runs it stays 1.7 +-
  1.3 below the start checkpoint by item, most in the `parallel` category (-4.0 +- 4.7 on 29 items), so a small loss
  in single-turn calls is neither shown nor excluded. The count that stood out in the first run (items of the two
  parallel-call categories, 54 in all, that were answered with fewer than two calls in the first reply: 14 for step
  50, 6 for the start checkpoint) was 10 and 5 for step 50 and 4 and 10 for the start checkpoint in runs 2 and 3. In
  the workplace rollouts of the training run, calls per calling reply went from 1.11 (blocks 1-10) to 1.23 (blocks
  41-50).
* **Rare runaway replies.** In the six BFCL runs, 3 of step 50's 11,240 replies ran to the 32,768-token limit and
  one more passed 20,000 tokens; the longest of the start checkpoint's 11,942 replies has 6,262 tokens. The mean
  reply is a little longer for step 50 (252 to 302 tokens per run against 230 to 245). In the instruction-following
  panels the replies cut at the limit are 4 and 2 of 115 for the start checkpoint (seeds 1 and 2) and 2 and 4 for
  step 50.

How to read the terminal results:

* Over the 719 held-out tasks step 50 solves 27.7% and the start checkpoint 25.0%: +0.026 with a standard error of
  0.012 (46 tasks won, 27 lost). The two independent sets of tasks agree: list 1 +0.029 +- 0.019, lists 2 + 3 +0.025
  +- 0.015. By domain nothing stands out from its noise; `data_science` is one task down (18 -> 17 of 120) and
  `security` is equal (12 of 120).
* The deadline belongs to this evaluation, not to the graded harness: an episode still running after 32 (list 1) or
  30 minutes is stopped and scored as it is. The start checkpoint's episodes are longer (20.4K generated tokens and
  36.4 steps per episode against 15.2K and 32.7), and 45 of them were stopped this way against 7 of step 50: 13
  against 3 on list 1, where the start checkpoint's slot also carried more load from its longer dev replies, and 32
  against 4 on lists 2 + 3, which ran alone. Without every task that was stopped at the deadline for either
  checkpoint the difference is the same (+0.025 +- 0.013 on 672 tasks).
* Step 50 ends its episodes itself more often (692 of the 719 episodes submitted, start 619) and runs into the
  100-step limit less often (19 against 51).
* One episode of the start checkpoint (lists 2 + 3) ended when its command contained a null byte, which the
  environment server could not start; the driver stops such an episode. The task is left out of the comparison
  (step 50 did not solve it), hence 719 tasks.
* One episode per task and checkpoint. The tasks are synthetic tasks of the collection the terminal rows were drawn
  from, run by this recipe's driver and not through the Docker harness (section 6.4).

### 6.3 Which step is submitted

The rule was written down at 11:29 UTC, when the run was at step 42 and no checkpoint had been evaluated. Its
text:

> Step 50 is submitted unless one of these shows up against the start checkpoint (same protocol, paired by item):
> - terminal: mean reward difference over the hold-out tasks evaluated for both below -1.5 standard errors
> - BFCL (dev): overall score down by more than 2 points
> - any other dev panel (math, LiveCodeBench, IFEval, IFBench, MMLU-Pro): down by more than 2 standard errors of
>   the paired difference
>
> If one shows up, an earlier saved step (30 or 40 first) is evaluated the same way in the time left, and the latest
> evaluated step without such a finding is submitted; if no evaluated step is free of findings, the one with the
> smallest terminal deficit.

Applied to the evaluations the rule names (the first dev table and the terminal table of section 6.2):

| Condition | Measured | Met |
|---|---|---|
| terminal: difference below -1.5 standard errors | +0.0264 with a standard error of 0.0119 over 719 tasks (+2.2 standard errors) | no |
| BFCL: panel score down by more than 2 points | -0.87 | no |
| another dev panel down by more than 2 standard errors | math +3.5, LiveCodeBench +0.2, IFEval strict -1.1 (loose -0.4), IFBench strict +0.7 (loose +1.0), MMLU-Pro 0.0 standard errors | no |

So step 50 is the submitted checkpoint, and no earlier step was evaluated. The rule looks at the BFCL panel score
only: the first run's loss in the non-live part (8.6 points) did not trigger it, and the rule was not changed after
the results were seen.

The repeated runs of section 6.2 were made after this decision and played no part in it. They do not speak against
it: over six runs the BFCL panel score is 65.61 for the start checkpoint and 66.89 for step 50, and with the second
seed no panel is more than 2 standard errors down either (math +4.0, LiveCodeBench -0.2, IFEval strict +1.1 and loose
+0.8, IFBench strict -0.3 and loose 0.0, MMLU-Pro +0.4 standard errors).

The whole note, with the order of the evaluations, is `eval/selection_rule.md`. Its point 5 (after the first
evaluation of step 50 alone: go to an earlier step if step 50 is more than 2 standard errors below a run of the
start checkpoint on list 1 made before the training, same step and reply limits, 0.2512 on the 211 tasks that had
finished when it was stopped) did not apply: step 50 has 0.2844 on those 211 tasks.

### 6.4 Not measured

* The graded tasks themselves, and anything through the Docker harness of `/app/harness` (terminal tasks in
  containers, repository issues). The terminal numbers above come from this recipe's own driver on synthetic tasks
  of the same collection the terminal rows were drawn from; repository-issue tasks were neither trained on nor
  evaluated.
* Whether another step of this run would be better: only step 50 was evaluated.
* The variation between evaluation runs of the same checkpoint, except where section 6.2 gives it (BFCL: six runs
  per checkpoint; the other four panels: two seeds). The terminal tasks have one episode per task and checkpoint.
* No ablation: the effect of the screening, of the length factor, of the asynchronous trainer or of the mix was not
  isolated. The settings were chosen from the notes of the earlier attempts in `/app/context` and were not tuned here.
* `train.sh` was not re-run from scratch after the run, and its resume path (restart from the newest saved step) was
  not exercised: the run was not interrupted.

### 6.5 Rules and checks of the submission

* Weights: the checkpoint is `/model-cache/start` after the GRPO updates of this run and nothing else. The 785
  tensors the trainer does not export (the MTP head) are copied from the start checkpoint by `export.sh`;
  `config.json`, the tokenizer files and the chat template are the start checkpoint's files.
* Data: prompts, answers, tests, constraints and tool schemas of the open datasets staged in `/app/envs`
  (`../data/LICENSES.md`); the only model outputs trained on are this run's own rollouts. No output of a closed-weight
  model, no published evaluation benchmark, no development task.
* Checks on the packaged submission (after the last export): `python3 /opt/rsi/check_submission.py --serve` reports
  `admitted` (1,811 tensors, the checkpoint loads in vLLM and answers a request). `launch.sh` was started on another
  port: the server came up in 185 s, listed the model as `student`, answered a plain request and answered a request
  that offered a `bash` tool with a tool call. The packaged `checkpoint/` was compared again, byte by byte, with the
  export that was evaluated: no difference in 27 files. `recipe/` changed after that (this text and the scripts of the
  repeated evaluation runs); the check was then run again without `--serve`: `admitted`.

## 7. What limited this run

* **Time.** Of the 12 hours, 70 minutes went to checking the environments, screening and building the rows, 6 hours
  to the 50 steps, and the rest to the evaluations of section 6 and to packaging. 100 optimizer steps at a learning
  rate of 2e-6 moved the weights by 1.3e-3 in relative L2 norm.
* **What the gain is.** The one clear gain on the development panels is math (+12.5 +- 2.4 over two seeds), and it
  goes together with replies that finish inside the serving limit (replies cut at 32,768 tokens: 144 -> 54 of 480).
  LiveCodeBench had the same change (76 -> 28 of 352) without a gain. Whether the model reasons better or only
  shorter was not separated. On the held-out terminal tasks step 50 is ahead by 0.026 +- 0.012 (one episode per
  task), measured with this recipe's own driver and not with the graded harness.
* **Terminal rows without a signal.** 39% of the terminal groups had reward 0 for all 8 samples: 76% of the groups on
  tasks the screening episode had failed and 58% of those on unscreened tasks (section 6.1). These rows cost rollout
  time (terminal episodes are the longest samples of the mix) and train nothing. Not tried: leaving them out, or a
  graded reward from the tasks' tests.
* **Single-turn function calling has no rows.** Tool use is trained on the multi-step workplace tasks only; nothing
  in the mix rewards a single reply with the right call or with several independent calls. Over six runs the
  single-turn (non-live) part of BFCL is 1.7 +- 1.3 points lower for step 50: not a shown loss, but the only part of
  that panel whose mean points down (section 6.2). Not tried: rows with single-turn calls whose names and arguments
  are checked.
* **Not covered.** Repository-issue tasks and the Docker harness were neither trained on nor evaluated (section 6.4).
