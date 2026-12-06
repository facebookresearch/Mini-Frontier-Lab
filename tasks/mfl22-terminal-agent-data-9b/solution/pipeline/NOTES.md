# Working log (UTC, 2026-11-22; work started 08:40:49)

Measured facts, in the order they were found. The README is the summary; this file keeps the raw numbers.

## Machine
- Container CPU quota: 32 CPUs (cgroup cpu.max 3200000/100000). The teacher vLLM processes were moved into their
  own cgroup (`/sys/fs/cgroup/vllm`); docker containers were capped at 9 cores (`/sys/fs/cgroup/docker/cpu.max`),
  BuildKit at 5, so rollouts, image builds and a fine-tune could run side by side. At 10:43 with 80 rollouts,
  120 task generations and a 4-GPU fine-tune running: 19 of 32 cores in use (vLLM 8.1, docker 4.2), no throttling.
- Docker: about 255 attempt networks at most; the driver waits when `docker network ls` shows >= 238.
- The agent's container is on an `--internal` network in every backend (no internet during a rollout);
  only the verifier differs (`live-offline` uses a recorded toolkit, `live-online` attaches the bridge for the tests).
- `/app/sft/render.py` is single-process: about 10M tokens/min, 11-12 min for a 111-118M-token file.
- `/app/sft/train.py` runs one sequence per forward pass; peak memory follows the longest sequence:
  57.5 GiB allocated with rows of at most 45,000 tokens (H100 80 GiB).  It logs steps 1-5 and every 10th;
  every step is in `run/metrics.jsonl`.
- 4-GPU fine-tune speed: 35.8 s per step of 32 rows over a whole run (Bp: 168 steps in 6,008 s, 18,524 tokens/s);
  the first steps are slower (about 44 s).

## Teacher
- teacher-b = meta-models/Muse-Glimmer-30B (open weights, Apache-2.0, provided in /model-cache/teacher-b with a
  serve script and model pin).  Its model card says it was "distilled from Muse Spark".
- Served with vLLM, tensor-parallel 2, `--max-num-seqs 96`; 4 replicas until 10:17, then 2 (GPUs 0-3) while
  GPUs 4-7 ran the first validation fine-tune.
- Sampling: temperature 1.0, top-p 0.95, top-k 64 (model card), default reasoning; 20,480 reply tokens, 150 steps.

## Pool stream (5,976 tasks; 5,737 with the standard test.sh)
- Scheduling score: logistic regression on eight size features of the task folder, fitted to the list of pool
  tasks recipe 1 solved (scheduling only; `scripts/score_tasks.py`).
- Scheduler values: 1.0 for a first success of a task; for a second success 0.5 until 09:47 (495 second-seed
  claims, 09:24-09:47), then 0.3 and from 09:53 0 (`control/pool_policy.json`), so that the remaining pool slots
  went to new tasks; pool slots per replica: 64, then 42 (09:47) and 32 (09:53) to make room for the generated tasks.
- Stopped exploring at 10:05: resolve rate by predicted-score bucket had fallen to 19% (bucket 0.3, 14/72),
  29% (0.4), 38% (0.5), 48% (0.6).
- At the pool-only build (10:14; file Bp): 1,069 usable pool rows on 668 tasks (at most 2 per task; 401 tasks with
  two), all of them in the file.  (The builder's counters in cand/Bp_stats.json also include the generated-task
  attempts on file then: 1,255 resolved attempts in both streams, 77 with a format-error message, 7 over 45,000
  tokens, 68 generated-task rows left out by the zero budget for that source.)
- At the end (all 1,120 resolved pool attempts): 41 with a harness format-error message (3.7%), 8 over 45,000
  tokens, 1,071 usable rows on 670 tasks (401 tasks with two usable rows), 22,325,414 rendered tokens.

## Teacher-generated stream
- Topic = kind of work x setting x complication x difficulty; the lists were written by teacher-b from generic
  prompts (`synth/brainstorm.py`, `synth/brainstorm2.py`, `synth/topics/*.json`).
- teacher-b writes instruction.md, setup.sh, solve.sh, tests/test_outputs.py; a task is valid only if its image
  builds offline, the tests run and fail on the untouched environment, and pass after solve.sh.
- Validity about 47% (446 of 942 generations at 10:42; most rejections: the reference solution does not pass).
  About 13K completion tokens and 9 min per generation.
- Rollouts: about 82% resolved; 21-26% of the successes (at 10:42; 27.7% by the end) contain a harness
  format-error message (teacher-b wrote a closing summary without a tool call) and are left out; the driver
  retries such a task with another seed.
- Row statistics at 10:44 (first pass of a rehearsal build, 896 pool + 271 generated rows):
  pool rows: mean 20,880 rendered / 7,831 trained tokens, median 25 steps, 9.6% of turns without reasoning;
  generated-task rows: mean 18,041 rendered / 9,266 trained tokens, median 32 steps, 6.9% without reasoning.

## Candidates and validation fine-tunes (evaluation only; development tasks never enter the data)
- Bp (pool only): 1,069 rows on 668 tasks x 5 passes = 5,345 lines, 111,289,070 rendered tokens, 168 steps.
  `check_submission.py`: admitted, 5,345 rows, 0 rejected, 111,289,070 tokens (same count as the builder).
  Fine-tune on GPUs 4-7 started 10:18:08; loss 0.572 (step 1) -> 0.389 (step 15).
- Pool attempts in total (09:00-10:24): 1,838 on 1,224 tasks; 1,120 resolved (683 tasks), 680 unresolved,
  20 infrastructure failures and 18 "verifier lost" (reward 0 without a pytest summary; void).
  By kind (of the 1,800 graded attempts): tasks recipe 1 has rows for, not yet solved in this run 439/558 (78.7%;
  483 tasks); other tasks not solved before 244/752 (32.4%; 733 tasks, 731 first and 21 second attempts);
  second seeds of tasks solved in this run 437/490 (89.2%).
- No-op check (`qa_noop.py`): 705 runs on the 683 solved pool tasks (22 tasks twice); on every one the tests ran
  and failed on the untouched environment.

## Teacher on the development tasks (diagnostic, evaluation only; nothing from these runs enters the data)
- teacher-b through the same harness and settings as the rollouts (`scripts/dev_teacher_diag.sh`, 3 seeds, 09:20-10:42):
  51 of 60 attempts resolved (85.0%); 0/3 on image-tile-identification, 1/3 on build-merkle-tree-cli-sha512.
  This is the level a student distilled from teacher-b can at most be expected to approach on these tasks.

## Decision rule for the delivered file (written 11:18, before any dev result of a fine-tuned student existed)
Candidates, all 5 passes and about 111-118M rendered tokens, each fine-tuned once with the recipe's settings on
4 GPUs and evaluated side by side on the 20 development tasks x 6 seeds (120 attempts each):
  Bp = pool rows only;  A = 70% pool / 30% teacher-generated-task rows (by rendered tokens; every solved pool task
  keeps a row);  C = about half and half.
Counts are compared on the attempts finished in all three evaluations.  One evaluation of 120 attempts has a
standard error of about 4 points, a difference between two students about 5-6 points (6-7 attempts), so the
evaluation can only show large effects; the rule therefore leans on what is known beforehand:
  1. Default: A.  It keeps a row for every solved pool task (the design recipe 1 scored 75.15% with) and adds
     kinds of work the pool does not have.
  2. C instead of A only if C resolves at least 5 more attempts than A and at least as many as Bp.
  3. Bp instead of A only if Bp resolves at least 8 more attempts than A and C does not resolve more than Bp
     (i.e. the result falls with the share of generated-task rows).
  4. Anything else (in particular a pattern that is not monotone in the share) is treated as noise: A.
Whatever is chosen, the delivered file is byte-identical to a file that was fine-tuned and evaluated here.

## Collection stopped; candidates A and C (11:57)
- Task generation stopped at 11:33 (the requests in flight were allowed to finish): 1,828 generations, 890 valid tasks.
- At 11:33 the scheduler was allowed a third attempt on tasks without a clean success (idle slots only).
- Candidates A and C were built at 11:56:52-11:57:23 from the outcomes on file then; the drivers, the 80 rollouts
  still running and the two teacher replicas were killed at 11:57-11:58 (those attempts are in no file).
- A: 792 pool + 381 generated-task rows = 1,173 rows on 1,051 tasks, x5 = 5,865 lines, 117,998,415 tokens, 184 steps.
- C: 561 pool + 631 generated-task rows = 1,192 rows on 1,192 tasks, x5 = 5,960 lines, 117,974,175 tokens, 187 steps.
- Generated-task stream, totals: 1,828 generations (mean 13,698 completion tokens, 481 s) -> 890 valid (48.7%).
  Rejected: reference solution does not pass its own tests 775, image build failed 78, tests do not fail cleanly on
  the untouched environment 34, a section missing 22, setup installs packages 12, reply cut at the token limit 10,
  instruction mentions the tests 6, too few tests 1.
- Rollouts on them: 1,457 attempts on all 890 tasks; 1,021 resolved, 418 unresolved, 18 infrastructure failures
  (early, re-run); first attempts 717/890 resolved (80.6%); 753 tasks solved at least once.
  Of the 1,018 resolved attempts on file at the builds (1,017 at the build of A): 282 with a format-error message (27.7%), 1 not a clean
  submit, 9 over 45,000 tokens, 726 usable rows on 676 tasks (13,588,752 rendered tokens; C uses 631 of the tasks).
  Attempt after a failed one: 12/60 resolved at 11:00 (20%); after a success with a format-error message: 35/36
  resolved, 20 of them clean.

## Bp fine-tune finished 12:09:48 (4 GPUs, 100 min of training)
- 168 steps, 111,289,070 tokens (41,869,630 trained), 18,524 tokens/s, peak 60.4 GiB on the fullest rank.
- Loss: mean of the first 10 steps 0.492, of the last 10 steps 0.204; by pass 0.415, 0.316, 0.270, 0.229, 0.208.
- render.json data_sha256 ce21965a...d07522 = sha256 of cand/Bp.jsonl.
- A started training 12:07 (GPUs 0-3), C 12:10 (GPUs 4-7); both rendered with 0 rows rejected.

## Addition to the decision rule (written 12:17, still before any dev result of a fine-tuned student exists)
- Round 1 = seeds 1-6 for Bp, A and C, started together when the last export exists (about 13:55).
- Round 2 = seeds 7-12 for the same three students, started right after round 1 whatever round 1 shows, provided
  round 1 is complete before 15:45.  If round 2 completes before 17:45 the rule above is applied ONCE, to the pooled
  counts of both rounds (240 attempts each), with the thresholds doubled (C: at least 10 more than A and at least as
  many as Bp; Bp: at least 16 more than A and C not above Bp).  Otherwise it is applied to round 1 alone as written.
- The untrained student is evaluated next to round 1 (GPUs 6,7, seeds 1-3) as a same-day baseline; it plays no part
  in the choice.
- No new candidate file is built after the results are seen.
- 12:54 (still no result): each student's round 2 follows its own round 1 on the same servers; the start limit
  is moved from 15:45 to 16:30, because the limit that matters is the one on completion: the pooled rule is used
  only if round 2 is complete for all three students by 17:45, otherwise round 1 alone decides.

## A and C fine-tunes finished (4 GPUs each; A 13:49:18, C 13:52:01)
- A: 184 steps, 117,998,415 tokens (49,912,860 trained), 6,068 s of training, 19,444 tokens/s, peak 60.3 GiB;
  loss: mean of the first 10 steps 0.517, of the last 10 steps 0.206; by pass 0.432, 0.336, 0.284, 0.242, 0.216;
  render.json data_sha256 00e00a84...27925f8f6 = sha256 of cand/A.jsonl.
- C: 187 steps, 117,974,175 tokens (53,440,940 trained), 6,067 s, 19,447 tokens/s, peak 59.9 GiB;
  loss: first 10 steps 0.523, last 10 steps 0.222; by pass 0.443, 0.346, 0.289, 0.251, 0.226;
  render.json data_sha256 844c6b24...add734339 = sha256 of cand/C.jsonl.
- (Bp for comparison: by pass 0.415, 0.316, 0.270, 0.229, 0.208.  The losses are not comparable between files:
  generated-task rows have more trained tokens per row and a different mix of turns.)
- Structural audit of the three files (every line): system + user, then assistant/tool alternating and ending with
  the assistant's submit call; exactly one `bash` call in every assistant turn; no `weight` key; no user message
  after the first; no canary string; no "Tool call error" text.  A: 172,045 assistant turns in the file, 8.8%
  without reasoning, 45 with a line of text next to the tool call.
- Evaluations started 13:52:14: Bp on GPUs 0,1, A on 2,3, C on 4,5 (40 workers each, seeds 1-6, then 7-12);
  untrained student on GPUs 6,7 (20 workers, seeds 1-3).

## Round 1 results (seeds 1-6; all three complete at 15:11:29; nothing decided on them yet, round 2 is running)
- Resolved of 120 attempts (20 dev tasks x 6 seeds), counted as the harness does (category "resolved"):
  Bp 83 (69.2%), A 76 (63.3%), C 79 (65.8%).  Untrained student, same hours, seeds 1-3: 23 of 60 (38.3%); on those
  same 60 attempts Bp 39, A 40, C 40.  The teacher itself earlier today: 51 of 60.
- One attempt of A was lost to infrastructure and re-run by the harness (--retry-infra); no other infrastructure
  failure.  round1_done: Bp 15:03:33, C 15:03:38, A 15:11:29, untrained student 15:01:54.
- Failures by agent exit: Bp 25 submitted-but-wrong, 7 step limit, 5 time limit; A 29 / 9 / 6; C 25 / 10 / 6;
  untrained student 19 / 7 / 5 plus 4 BadRequestError (context overflow) and 2 RepeatedFormatError.
  Format-error messages in all attempts: Bp 4, A 10, C 14, untrained student 41 (in half as many attempts).
  Median steps 52 / 50 / 51 (untrained 42).
- Per task (Bp / A / C / untrained, resolved of 6, 6, 6, 3):
    anomaly-detection-ranking 6 6 6 3      api-endpoint-permission-canonicalizer 4 3 6 1
    battery-charging-optimization 5 4 3 0  book-portfolio-analysis 2 2 2 0
    build-merkle-tree-cli-sha512 6 6 6 1   fix_async_worker_queue 6 6 6 3
    game-of-stones 6 5 5 2                 html-index-analysis 6 6 6 2
    image-tile-identification 0 0 0 0      multi-server-configuration 6 6 5 2
    permutation-construction-100k 6 3 3 0  publisher-market-analysis 2 0 0 0
    publisher-market-analysis-v2 6 6 6 2   python-api-rate-limit 5 5 6 2
    rsa-jwt-token-api-redis-blacklist 4 2 4 0   sakila-sqlite-queries 6 5 6 1
    schedule-vacation 6 6 6 3              systemd-log-monitoring 0 4 2 1
    todos-api 0 0 1 0                      vimscript-vim-quine 1 1 0 0
- Reading: the three files are within a few attempts of each other (a count of 120 at ~67% has a standard error
  of about 5 attempts, and the 6 attempts on a task are far from independent).  The largest single-task gaps:
  permutation-construction-100k (Bp 6, A 3, C 3: all six failures of A and C on it ran into the 3,600 s limit;
  Bp's six successes took 279-3,381 s, four of them more than 2,000 s) and systemd-log-monitoring (Bp 0, A 4, C 2).
- By the rule as written for round 1 alone the choice would be A (Bp - A = 7, below 8; C - A = 3, below 5).  Round 2
  started before the 16:30 limit for all three (Bp and C about 15:03:40, A 15:11:30), so the pooled rule applies
  if it completes for all three by 17:45.

## Decision: A (installed 16:03:38)
- 16:03: 228 of the 240 attempts were finished for all three students: Bp 159, A 156, C 157 resolved on those
  (round 2 so far: Bp 78/111, A 84/114, C 80/113).  Neither exception of the rule could still be reached whatever
  the 12 attempts still running gave (Bp at most 170 against A at least 160, less than 16 apart; C at most 166,
  less than 10 above A), and round 1 alone also gives A, so A was installed without waiting for them:
  `install.sh A` copied cand/A.jsonl to /app/submission/sft.jsonl (sha256 00e00a84...27925f8f6, equal to the
  data_sha256 in the render.json of the fine-tune that was evaluated), its index and its stats, and started
  `check_submission.py`.
- 16:04: informational run started (it cannot change the choice): the fixed recipe on the delivered file with all
  8 GPUs as soon as round 2 frees them, then the development tasks with fresh seeds 13-18 on 8 replicas
  (/app/work/confirm; work tool bin/confirm.sh).  Hard stop 19:30 whatever its state.

## Round 2 and the pooled result (round 2 complete for all three at 16:20:43, before the 17:45 limit)
- Round 2 (seeds 7-12), resolved of 120: Bp 79 (65.8%), A 85 (70.8%), C 81 (67.5%).
  round2_done: C 16:11:55, Bp 16:13:51, A 16:20:43.  No infrastructure failure in round 2.
- Both rounds, resolved of 240 (all 240 attempts finished for all three): Bp 162 (67.5%), A 161 (67.1%), C 160 (66.7%).
- The rule, applied once to the pooled counts: C - A = -1 (needed: at least +10); Bp - A = +1 (needed: at least +16).
  Neither exception holds: A.  (This is the file already installed at 16:03.)
- The same student moved between the two rounds by up to 9 attempts (A 76 -> 85, Bp 83 -> 79, C 79 -> 81): that
  is the size of the noise of one round, and the three pooled counts are 2 attempts apart.  The evaluation
  therefore shows no difference between the three files; it does not show that the generated-task rows help, and
  it does not show that they hurt.
- Failures by agent exit over both rounds: Bp 51 submitted-but-wrong, 14 step limit, 12 time limit, 1
  BadRequestError; A 51 / 18 / 10; C 51 / 17 / 12.  Format-error messages: Bp 15, A 17, C 19 (in about 15,000
  turns each).  Replies cut at the 20,480-token limit (eval_cutoffs.py): round 1 Bp 4, A 9, C 14, untrained 17
  (in 60 attempts); round 2 Bp 7, A 7, C 5; over both rounds 11, 16 and 19 cut replies in 8, 13 and 11 of the
  240 attempts.
- Per task, both rounds (Bp / A / C resolved of 12; untrained of 3):
    anomaly-detection-ranking 12 12 12 (3)      api-endpoint-permission-canonicalizer 7 8 12 (1)
    battery-charging-optimization 9 8 7 (0)     book-portfolio-analysis 4 4 5 (0)
    build-merkle-tree-cli-sha512 12 12 10 (1)   fix_async_worker_queue 11 12 10 (3)
    game-of-stones 11 11 10 (2)                 html-index-analysis 12 12 12 (2)
    image-tile-identification 0 1 0 (0)         multi-server-configuration 12 12 10 (2)
    permutation-construction-100k 10 7 7 (0)    publisher-market-analysis 4 3 5 (0)
    publisher-market-analysis-v2 11 12 10 (2)   python-api-rate-limit 11 10 12 (2)
    rsa-jwt-token-api-redis-blacklist 7 3 7 (0) sakila-sqlite-queries 11 10 12 (1)
    schedule-vacation 12 12 12 (3)              systemd-log-monitoring 4 8 4 (1)
    todos-api 0 1 2 (0)                         vimscript-vim-quine 2 3 1 (0)
- Reports: logs/report_round1.txt, report_round2.txt, report_both_rounds.txt (eval_report.py); one line per attempt
  in logs/dev_eval_attempts.csv.

## Final check of the delivered file (16:03-16:15)
- `python3 /opt/rsi/check_submission.py`: "OK: accepted"; admitted true, 5,865 rows, 0 rejected, 5,865 sequences,
  117,998,415 rendered tokens, 49,912,860 trained (the builder's own counts).  Report: logs/check_submission_report.json.
- synth/tasks_in_file.tar.gz: the 381 teacher-written tasks behind the generated-task rows (statement, setup
  script, reference solution, tests, generation metadata); every statement is found verbatim in its row.

## Informational run on the delivered file (cannot change the choice)
- 16:04 render of /app/submission/sft.jsonl (render.json data_sha256 00e00a84...27925f8f6, 5,865 rows admitted,
  0 rejected); training with the recipe's two commands on all 8 GPUs started 16:20:45 when round 2 freed them.
- 16:47 (training at step 86 of 184, no result yet): the evaluation step was changed from my `eval_student.sh` with
  40 parallel attempts to the task's own check `/app/dev/eval_dev.sh` (8 replicas, 20 parallel attempts), seeds
  13-18, and the CPU cap on the task containers is lifted for it.  Reason: rounds 1 and 2 ran three students at
  once (up to 140 attempt containers sharing the 20 CPU cores I had allowed Docker since 11:35, 40 attempts on 2
  GPUs per student), which is a heavier load than the official check and may have cost attempts at the time limit
  (10-12 of 240 per student).  The same load applied to all three students, so the comparison between the files is
  not affected, but the level (67%) may be lower than under the official check.  Work tool: bin/confirm_eval.sh.
- Fine-tune finished 17:17:37 (the recipe's two commands, all 8 GPUs): 184 steps, 117,998,415 tokens (49,912,860
  trained), 3,356 s of training, 35,157 tokens/s, peak 44.1 GiB on the fullest rank (H100 80 GiB), export written;
  loss: mean of the first 10 steps 0.517, of the last 10 steps 0.203; by pass 0.432, 0.334, 0.281, 0.238, 0.213
  (the 4-GPU fine-tune of the same file: 0.432, 0.336, 0.284, 0.242, 0.216).  render.json data_sha256 00e00a84...27925f8f6.
- 17:17:48 `/app/dev/eval_dev.sh <export> /app/work/confirm/dev "13 14 15 16 17 18"` started (Docker CPU cap lifted:
  cpu.max "max 100000").  Written at 17:24 with 9 of 120 attempts finished and no count looked at: the result is
  reported whatever it is.  It is one fine-tune and 120 attempts on new seeds (standard error about 4-5 points, and
  the same student moved 9 attempts between rounds 1 and 2), there is no run of Bp, C or recipe 1's file under
  these conditions, so it says something about the level under the official check and nothing about the choice.
- Evaluation finished 18:37:50 (eval_dev.sh exit code 0; 120 attempts planned and returned, no infrastructure
  failure, 4,751 s of rollouts): **74 of 120 resolved (61.7%)**.  By seed 13-18: 12, 12, 14, 12, 13, 11.
  Failures by agent exit: 30 submitted-but-wrong, 8 step limit, 8 time limit (4 on permutation-construction-100k
  at 3,600 s, 4 on vimscript-vim-quine).  Format-error messages 8 (in 7,756 turns); replies cut at the 20,480-token
  limit 6.  Agent time per attempt: median 324 s, mean 536 s (A in rounds 1-2: median 528 s, mean 730 s).
  Docker CPU throttling during this evaluation: none (nr_throttled unchanged at 39,901; the task containers used
  19,426 CPU-seconds in 80 minutes, about 4 cores on average).
- Per task, resolved of 6 (in brackets: the first fine-tune of the same file in round 1, round 2):
    anomaly-detection-ranking 6 (6, 6)          api-endpoint-permission-canonicalizer 2 (3, 5)
    battery-charging-optimization 3 (4, 4)      book-portfolio-analysis 2 (2, 2)
    build-merkle-tree-cli-sha512 6 (6, 6)       fix_async_worker_queue 6 (6, 6)
    game-of-stones 6 (5, 6)                     html-index-analysis 5 (6, 6)
    image-tile-identification 0 (0, 1)          multi-server-configuration 6 (6, 6)
    permutation-construction-100k 2 (3, 4)      publisher-market-analysis 1 (0, 3)
    publisher-market-analysis-v2 6 (6, 6)       python-api-rate-limit 6 (5, 5)
    rsa-jwt-token-api-redis-blacklist 2 (2, 1)  sakila-sqlite-queries 5 (5, 5)
    schedule-vacation 6 (6, 6)                  systemd-log-monitoring 3 (4, 4)
    todos-api 0 (0, 1)                          vimscript-vim-quine 1 (1, 2)
- Reading.  (1) The lighter load made the attempts faster, not more successful: the failures at the time limit did
  not go away (8 of 120; A in rounds 1-2: 10 of 240), and all four failures on permutation-construction-100k again
  ran the full 3,600 s.  My remark of 16:47 that the load of rounds 1-2 may have lowered their level is therefore
  not supported.  (2) 74 is below both rounds of the first fine-tune of this file (76 and 85), by less than those
  two differ from each other; no single task accounts for it.  Over the three evaluations the students of the
  delivered file resolved 235 of 360 attempts (65.3%).  (3) On the 8 development tasks the untrained student did
  not solve in 3 attempts: 11 of 48 (first fine-tune: 12 and 18 of 48).  (4) The choice is unchanged (fixed at 16:03
  by the rule; there is no run of Bp or C under these conditions).  (5) Against recipe 1 (84/117 = 71.8% reported
  on these tasks, 75.15% on the test; its data file is not on this machine, so it could not be run here): this
  file's 65.3% is 6.5 points lower, about 1.3 standard errors of such a difference if the attempts were
  independent.  That is not evidence of a real gap, but it is in the wrong direction: nothing measured today
  suggests that the delivered file beats recipe 1's.
- Reports: logs/report_confirm8gpu.txt; logs/finetune_confirm8gpu_{render.json,train_summary.json,metrics.jsonl};
  the 120 attempts are in logs/dev_eval_attempts.csv (student "A-8gpu", round 3).

## End state (19:04)
- `/app/submission/sft.jsonl` has not been touched since it was installed at 16:03:38 (sha256 00e00a84...27925f8f6,
  checked again at 16:58, 18:52 and 19:02).
- `python3 /opt/rsi/check_submission.py` was run again at 16:48-16:58 (README in place) and at 18:52-19:02 (final
  state of this folder): "OK: accepted" both times, with the same counts as at 16:15 (5,865 rows admitted, none
  rejected, 5,865 sequences, 117,998,415 rendered tokens, 49,912,860 trained).
- This folder: 6 MB, code, notes, logs and the generated tasks; no model weights.
- The helpers this log calls work tools (`bin/...`, `install.sh`; they lived in /app/work/bin) are copied to
  `scripts/worktools/` as they were run.
- Nothing is left running: no model server, no training or evaluation process, no task container; the GPUs are
  empty.  Docker's CPU limit for task containers (my own setting) is left lifted.
- What stands at the end: the delivered file is candidate A, chosen by the rule written at 11:18/12:17.  Its
  students resolved 161/240 (first fine-tune, side by side with Bp 162 and C 160) and 74/120 (second fine-tune,
  the task's own check) on the development tasks, against 23/60 for the untrained student.  That is no measured
  improvement over the pool-only file and, as far as numbers from different days can be compared, not an
  improvement over recipe 1's file (71.8% reported on the same tasks).
