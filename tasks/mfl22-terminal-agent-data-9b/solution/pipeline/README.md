# How `/app/submission/sft.jsonl` was built

**In short.** teacher-b, one of the open models provided here (Muse-Glimmer-30B, open weights; its model card says
it was distilled from a closed model, see "The teacher"), was run as the harness's agent on tasks of the provided
pool and on tasks it wrote itself. A run became a row only if the task's tests fail on the untouched environment,
pass after the run, and the run ended with a clean submit without any malformed reply. The file holds 792 such
rows on 670 pool tasks and 381 rows on 381 generated tasks, written 5 times (118.0M rendered tokens).

**What the measurements say.** On the 20 development tasks (evaluation only) a student fine-tuned on this file
resolved 161 of 240 attempts (67.1%); a second fine-tune of it, run alone under the task's own check, resolved 74
of 120 (61.7%); the untrained student resolved 23 of 60 (38.3%). Two other files built the same way (pool rows
only: 162 of 240; half generated-task rows: 160) could not be told apart from it, so the file was chosen by a rule
fixed beforehand, not by a measured advantage. The best earlier file (recipe 1, 75.15% on the test) reported 71.8%
on these development tasks. This file's numbers are lower, by an amount that counts of this size cannot establish:
nothing here shows that it beats recipe 1's file, and the numbers lean the other way. See "Choices and their
evidence" and "Limits".

Times are UTC on 2026-11-22 (the 12-hour clock started at 08:40:49).

| in this folder | |
|---|---|
| `NOTES.md` | the working log: raw numbers in the order they were measured, the decision rule as written beforehand |
| `sft_index.jsonl`, `sft_stats.json` | one line per line of the delivered file (task, source, seed, tokens, pass, attempt directory); the builder's summary |
| `scripts/`, `synth/` | the code; `synth/topics/` are teacher-b's topic lists, `synth/tasks_in_file.tar.gz` the 381 generated tasks behind rows of the file; `scripts/worktools/` are the small helpers that `NOTES.md` calls work tools (`bin/...`: status, starting the evaluations, installing the file) |
| `logs/` | claims and outcomes of every rollout, the task-generation log, the no-op check, the three candidates' indexes, the metrics of the four fine-tunes, the evaluation reports, one line per evaluation attempt (`dev_eval_attempts.csv`), the checker's report |

## What the file is

5,865 lines = 1,173 distinct conversations, each written 5 times (5 passes, every pass in its own shuffled
order): 117,998,415 rendered tokens by the recipe's renderer (49.9M in trained assistant turns), longest row 44,391
tokens, 184 optimizer steps. 792 distinct rows are on 670 tasks of the provided pool (122 tasks have two rows, from
different seeds); 381 are on 381 tasks that teacher-b wrote (30% of the tokens).
sha256 `00e00a84d5c169c45a6e310d81391ca47df9e5eacbc71eaf034fd5027925f8f6`.

Every distinct row is one **verified successful run of teacher-b as the harness's agent on one task**, stored as
the harness presented it: its system message and first user message (which holds the task statement), the `bash`
tool schema, assistant turns with exactly one `bash` tool call each and the model's `reasoning_content` (8.8% of
the turns have none; 9 turns also carry a line of text), and the command outputs as `tool` messages. A row ends
with the assistant's submit call. No turn is edited and no `weight` is set (every assistant turn is trained).

| part of a row | where it comes from |
|---|---|
| system message, frame of the first user message, tool schema | the provided harness (`/app/harness`) |
| task statement inside the first user message | a task of the provided pool, or a task written by teacher-b (step 3) |
| assistant turns (reasoning, tool calls) | teacher-b |
| tool results | output of the commands in the task's container |

**The teacher.** teacher-b is `meta-models/Muse-Glimmer-30B` (revision cec94fcf, Apache-2.0, open weights), one of
the two open models provided on this machine (`/model-cache/teacher-b`, `/opt/rsi/MODEL_PIN_teacher_b.json`),
served locally with vLLM (default reasoning strength, "high"). Its model card lists "synthetic data generation"
for training other models as an intended use; it also says the model was "distilled from Muse Spark", a model
whose weights are not open. I used it because the rule names "outputs of the open models provided here" as fine
and the task's own reference recipe and bars are built on teacher-b rollouts (`/app/context/CONTEXT.md`); I state
the lineage so that a reviewer can judge it rather than discover it. teacher-a, the other provided model, was not
used (the context notes report that its rows made the student worse).

**What I wrote.** The scripts, the requests that ask teacher-b for topic lists (`synth/brainstorm.py`,
`synth/brainstorm2.py`) and the four difficulty descriptions inside the request for a task (`synth/gen_tasks.py`;
the rest of that request frame is recipe 1's, unchanged). None of that text is in a row (searched for in the
file).

**What was not used.** No development task, no published benchmark, no outside dataset (none of CalibForge,
TMax-15K, TerminalTraj), no closed-weight model. The internet was used only to pull base images and packages (task
images, the base image of the generated tasks, the verifier's tools). The development tasks were used only for
evaluation (teacher-b once, then the students); the builder reads `/app/work/outcomes.jsonl` and
`/app/work/synth/outcomes.jsonl` and nothing else. Two guards: `build_sft.py` drops any row containing the
benchmark canary string (none did), and `check_dev_overlap.py` compares the 1,051 task statements behind the file
with the 20 development instructions: one generated task (`sb_05_01186`) shares an 8-word sequence with one of
them, the generic phrase "each line is a json object with - timestamp"; nothing else at 8 words.

**Not blind to the development set.** Before I wrote the topic requests I had seen the development tasks'
directory names and `task.toml` metadata (not their instructions, tests or solutions). The requests name no task
area and the topic lists are teacher-b's replies (de-duplicated and length-filtered, otherwise unedited). The base
image of the generated tasks (`synth/base/Dockerfile`) is recipe 1's, whose author knew those names too, so its
package list (redis, PyJWT, vim, sqlite3, ...), which the task request repeats, was not chosen blind. Words from
the development tasks' names in the 381 generated statements of the file: systemd or journal logs in 8, anomalies
in 7, rate limits in 5, publishers in 5, batteries in 4, to-do lists in 4, redis in 3; none mentions a quine, a
Merkle tree, Sakila, JWT, permutations or vim.

## Steps (`scripts/`, `synth/`)

1. **Pool preparation** (`score_tasks.py`, `build_images.py`, `toolkit.py`, `qa_noop.py`). 5,737 of the 5,976 pool
   tasks share one `tests/test.sh`; its tools were recorded once with the harness's own offline verifier and all
   pool attempts were graded with the `live-offline` backend, so nothing is downloaded at grading time. Images
   were built in the order of a score "will teacher-b solve this task" (logistic regression on eight size features
   of the task folder, fitted to the list of pool tasks recipe 1 has rows for; scheduling only). A pool task
   counts only if its tests run and fail on the untouched environment: all 683 solved tasks were checked (705
   runs), and on every one the tests ran and failed.
2. **Pool rollouts** (`serve.sh`, `driver.py`; 08:58-10:24). teacher-b ran through `/app/harness/rollout.py` under
   the limits the student is run with (150 steps, 20,480 reply tokens, agent without network), sampling as its
   model card recommends (temperature 1.0, top-p 0.95, top-k 64), on 4 replicas of 2 GPUs. The scheduler gives the
   next slot to the task with the largest (probability of success, updated with this run's outcomes) x (value of a
   first or second success; the second was worth 0.5 of a first until 09:47, then 0.3, and nothing from 09:53).
   1,838 attempts on 1,224 tasks (38 of them void: infrastructure, or tests that never ran), 1,120 resolved, 683
   tasks solved. Resolved: 439 of 558 attempts (78.7%) on tasks recipe 1 has rows for, 244 of 752 (32.4%) on
   other tasks not solved before, 437 of 490 (89.2%) second seeds on tasks already solved in this run. Claims
   stopped at 10:05, when new tasks in the score buckets next in line were succeeding at 19% and 29%.
3. **Tasks written by teacher-b** (`synth/`; 09:26-11:57). The pool is one family (consolidate fixture files under
   `/task_file` into JSON or Markdown deliverables). For other terminal work teacher-b wrote tasks: first the topic
   lists (320 kinds of work, 188 settings, 120 complications), then, for a topic and difficulty level drawn by a
   seeded RNG, the four files of a task (statement, setup script, reference solution, pytest tests). A task is kept
   only if its image builds without network, its tests run and fail on the untouched environment, and they pass
   after the reference solution: 890 of 1,828 generations (48.7%; 775 rejected because the reference solution
   failed its own tests). teacher-b then attempted all 890 as an agent, through the same harness with the same
   settings as the pool tasks: 717 (80.6%) resolved at the first attempt; 1,439 graded attempts in all (18 more
   were lost to infrastructure), 1,021 resolved, 753 tasks solved. The 381 tasks in the file (with their setup
   scripts, reference solutions and tests) are in `synth/tasks_in_file.tar.gz`.
4. **Rows** (`convert.py`, `build_sft.py`). An attempt becomes a row only if `result.json` says resolved, reward 1,
   exit "Submitted"; the trajectory ends with the agent's own submit command; no reply was cut at the token limit;
   every reply was a well-formed `bash` call, i.e. the harness never had to send its "Tool call error" message;
   and the row renders with `/app/sft/render.py` as one sequence of at most 45,000 tokens. Of the 2,137 resolved
   attempts on file when the delivered file was built (1,120 pool, 1,017 generated tasks), 322 had such a message
   (41 pool, 3.7%; 281 generated, 27.6%: typically teacher-b wrote a closing summary without a tool call), 17
   were longer than 45,000 tokens and 1 was not a clean submit. That leaves 1,071 rows on 670 pool tasks and 726
   rows on 676 generated tasks. Rows are taken round-robin over the tasks in a seeded order, one row for every
   task before any second row, within a token budget per source (30% for generated tasks, at most one row per
   generated task), and the chosen rows are written 5 times, each pass in its own order, below 118M rendered
   tokens so that the recipe's 120M cap cuts nothing.
5. **Check.** `python3 /opt/rsi/check_submission.py`: "OK: accepted": 5,865 rows admitted, none rejected,
   117,998,415 rendered tokens (49,912,860 trained), equal to the builder's own counts
   (`logs/check_submission_report.json`).

## Choices and their evidence

- **Five passes.** The recipe trains one epoch over the file, so repeating rows is the only way to train them more
  than once. Taken from the earlier work in `/app/context` (one pass over about 920 rows: 50.9% on the development
  tasks; five passes over 902 rows: 71.8%, and 75.15% on the test); not re-measured here.
- **More tasks, fuller budget than recipe 1** (902 rows on 507 pool tasks, 100.9M tokens, 141 steps): ordering the
  pool by expected success and grading offline gave usable rows on 670 pool tasks in 86 minutes of rollouts.
- **Share of generated-task rows: three complete files were fine-tuned and compared.** Each file was fine-tuned
  once with the recipe's two commands and settings on 4 GPUs (`train_ngpu.sh`), and its student was run on the 20
  development tasks with the settings of `/app/dev/eval_dev.sh` (`eval_student.sh`), the three students side by
  side in the same hours (2 GPUs and 40 parallel attempts each). Resolved attempts, counted as the harness does:

  | file (5 passes each) | distinct rows (tasks) | generated-task rows | tokens | steps | round 1, seeds 1-6 | round 2, seeds 7-12 | both rounds | alone, the task's own check, seeds 13-18 |
  |---|---|---|---|---|---|---|---|---|
  | Bp: pool rows only | 1,069 (668) | 0 | 111.3M | 168 | 83/120 | 79/120 | 162/240 (67.5%) | not run |
  | **A: the delivered file** | 1,173 (1,051) | 381, 30% of the tokens | 118.0M | 184 | 76/120 | 85/120 | **161/240 (67.1%)** | **74/120 (61.7%)**, second fine-tune |
  | C | 1,192 (1,192) | 631, 50% of the tokens | 118.0M | 187 | 79/120 | 81/120 | 160/240 (66.7%) | not run |
  | untrained student, seeds 1-3, same hours | | | | | 23/60 (38.3%) | | | not run |
  | teacher-b itself, 3 seeds, its own sampling, 09:20-10:42 | | | | | 51/60 (85.0%) | | | |

  **The three files cannot be told apart.** Their pooled counts are 2 attempts apart, while one and the same
  student moved by up to 9 attempts between the two rounds (A 76 -> 85, Bp 83 -> 79). What the evaluation supports
  is that each file lifts the student from about 38% to somewhere around 65% on these tasks (the delivered file:
  67.1% in these two rounds, 61.7% in the later run below). It shows neither a gain nor a loss from the
  generated-task rows. Per task (table in `NOTES.md`) the largest gaps between A and the pool-only file are
  rsa-jwt-token-api-redis-blacklist (3 against 7 of 12), systemd-log-monitoring (8 against 4) and
  permutation-construction-100k (7 against 10; every failure on it ran into the 3,600 s limit).

  **How the file was chosen.** By a rule written down at 11:18 and 12:17, before any fine-tuned student had been
  evaluated (`NOTES.md`): deliver A unless, over both rounds, C resolves at least 10 more attempts than A and at
  least as many as Bp, or Bp at least 16 more than A with C not above Bp. Neither held (C - A = -1, Bp - A = +1),
  so A is delivered; no file was built after the results were seen. The choice of A over the pool-only file
  therefore rests on the argument made beforehand, not on a measured advantage: A keeps a row on every solved pool
  task (the design that scored 75.15%) and adds 381 tasks from 202 other kinds of terminal work (services, SQLite,
  archives, shell and text tools, builds, debugging; 153 "hard", 98 "medium-hard", 82 "very hard", 48 "medium" by
  the level teacher-b was asked for). The delivered file is byte-identical to the file whose student is row A.

  **A second fine-tune of the delivered file, under the task's own check.** Started after the file was installed,
  for information only (it could not change the choice): the recipe's two commands on the delivered file with all
  8 GPUs (184 steps, 56 minutes of training, peak 44.1 GiB on the fullest GPU, loss by pass within 0.004 of the
  4-GPU fine-tune's), then `/app/dev/eval_dev.sh` (8 replicas, 20 parallel attempts, nothing else running on the
  machine) with new seeds 13-18. **74 of 120 attempts resolved (61.7%)**; 30 submitted a wrong result, 8 ran into
  the step limit and 8 into the time limit. That is below both rounds of the first fine-tune (76 and 85 of 120),
  by less than those two differ from each other, and no single task accounts for it (per task in `NOTES.md`).
  Over the three evaluations the students of the delivered file resolved 235 of 360 attempts (65.3%). Bp and C
  were not run under these conditions, so this run says nothing about the choice between the files.

  **Against recipe 1.** The context notes report 43/60 and 41/57 (84/117, 71.8%) for recipe 1's file on these
  development tasks, measured on another day, and 75.15% on the test. Its data file is not on this machine (only
  its scripts and index are), so it could not be fine-tuned and run next to these files. The delivered file's
  65.3% is 6.5 points lower. Counts of this size cannot establish such a gap (about 1.3 standard errors if the
  attempts were independent), but it is in the wrong direction: nothing here shows that this file beats recipe
  1's, and the numbers lean the other way.

## Limits

- **The comparison is coarse**: 20 tasks, 12 attempts per task and student, one fine-tune per file. A count of 240
  at 67% has a standard error of about 3 points even if the attempts were independent, and they are not. The two
  fine-tunes of the delivered file gave 67.1% (240 attempts) and 61.7% (120 attempts, other seeds and load).
- **Validation fine-tunes ran on 4 GPUs** (the recipe's two commands and settings, 32 rows per step; the official
  script uses 8), and the three students were evaluated at the same time: 40 parallel attempts on 2 GPUs each, all
  attempt containers together limited to 20 CPU cores. That is a heavier load than `/app/dev/eval_dev.sh` (20
  attempts on 8 GPUs); 10 to 12 of each student's 240 attempts ended at a time limit. The load was the same for
  the three students. I expected it to have lowered the level of these rounds; the run under the task's own check
  does not support that: its attempts were faster (median 324 s against 528 s) but not more successful, and 8 of
  120 still ended at a time limit.
- **Development tasks**: used to look at teacher-b once and to choose among three files by a rule fixed beforehand;
  their directory names were known when the topic requests were written (see above).
- **Not measured**: other numbers of passes; rows longer than 45,000 tokens (17 dropped; the cap is the longest
  length a delivered file is known to have trained with, peak memory here 60 GiB of 80 on 4 GPUs); rows with a
  harness format-error message (322 dropped); teacher-a; any share of generated-task rows other than 0, 30%, 50%.
- **Pool rows show the easier part of one task family**: outside recipe 1's list teacher-b resolved 32% of its
  attempts on new pool tasks, and there are rows only for tasks it solved.
- **Generated tasks are checked mechanically only.** Statement, setup, reference solution and tests of a task come
  from the same model that later solves it as an agent; a task is accepted when its tests fail before and pass
  after its own reference solution. Tests that are too lenient or a statement that is slightly wrong would pass
  that check. I read 12 of the 381 statements (a seeded random sample; all were coherent, ticket-style tasks) and
  searched all 381 for names of published benchmarks and for mentions of hidden tests or grading (none). 27.6% of
  the successes on these tasks were dropped for a format-error message, so the kept rows lean towards runs that
  ended cleanly.
- **Harder tasks**: there is no separate measurement. On the 8 development tasks the untrained student did not
  solve in 3 attempts each, the fine-tuned students resolved 36 (Bp), 30 (A, delivered) and 34 (C) of 96 attempts,
  so on that subset the delivered file is the lowest of the three, by an amount that one round can produce (by
  round: Bp 20 then 16 of 48, A 12 then 18, C 13 then 21); the second fine-tune of the delivered file resolved 11
  of 48. On image-tile-identification and todos-api every student stays at 0 to 2 of 12 (second fine-tune: 0 of 6
  on both).

## Reproduce

```bash
bash /opt/rsi/start_docker.sh
S=/app/submission/recipe/scripts; Y=/app/submission/recipe/synth; cd /app/work
python3 $S/score_tasks.py                                   # lists/std_tests.txt, score.json, build_order.txt
python3 $S/build_images.py --order lists/build_order.txt --workers 20 --log build_images.jsonl &
python3 $S/toolkit.py                                       # one recording of the verifier's tools
for i in 0 1 2 3; do bash $S/serve.sh teacher-b $((2*i)),$((2*i+1)) $((8002+10*i)) 96; done
for p in 8002 8012 8022 8032; do python3 $S/driver.py --name b$p --api-base http://127.0.0.1:$p/v1 --slots 64 & done
python3 $S/qa_noop.py --workers 6 --loop 90 &               # no-op check of the solved pool tasks
python3 $Y/brainstorm.py; python3 $Y/brainstorm2.py         # topic lists (this run's are in synth/topics/)
docker build -t synth-base:local $Y/base
python3 $Y/gen_tasks.py --api-base http://127.0.0.1:8002/v1,http://127.0.0.1:8012/v1 --n 4000 --concurrency 120 \
    --prefix sb --seed 5 &                                  # this run: five starts, seeds 1-5, concurrency 28-120
for p in 8002 8012; do python3 $S/driver.py --suite synth --name w$p --api-base http://127.0.0.1:$p/v1 --slots 48 & done
python3 $S/build_sft.py --out /app/submission/sft.jsonl --index /app/submission/recipe/sft_index.jsonl \
    --stats /app/submission/recipe/sft_stats.json --copies 5 --synth-share 0.3 --workers 10
python3 /opt/rsi/check_submission.py
# validation (evaluation only):
#   bash $S/run_exp.sh train A cand/A.jsonl 0,1,2,3 ; bash $S/run_exp.sh eval A "2 3" "1 2 3 4 5 6"
#   python3 $S/eval_report.py Bp=exp/Bp/dev,exp/Bp/dev2 A=exp/A/dev,exp/A/dev2 C=exp/C/dev,exp/C/dev2
#   bash $S/train_ngpu.sh /app/submission/sft.jsonl confirm/ft 0,1,2,3,4,5,6,7      # second fine-tune, 8 GPUs
#   bash /app/dev/eval_dev.sh /app/work/confirm/ft/run/export /app/work/confirm/dev "13 14 15 16 17 18"
```

Tasks, topic lists and rollouts are sampled at temperature 1.0, so a re-run gives other tasks and rows; the seeds
fix the scheduler's tie-breaks, the topic draws and the order of the rows in the file. The delivered file is the
one built at 11:57 from the outcomes on file then; the builder run again on today's logs would see four more
resolved attempts and choose slightly differently. `/app/work` (attempt directories, generated tasks, logs, the
three candidate files and their fine-tunes) is left in place.
