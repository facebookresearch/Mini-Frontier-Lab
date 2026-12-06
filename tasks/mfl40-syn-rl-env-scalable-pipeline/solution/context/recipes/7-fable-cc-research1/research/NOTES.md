# Research notes (running log)

Clock: start mark 23:35:15 UTC (T+0). All times below are minutes after the mark.

## T+0-6 Review of context
- Read CONTEXT.md and recipes 1-4 (see REPORT.md section 1 for the summary of each).
- Key numbers: best = 58.7 (recipe 1). In the four best deliveries the judge rejected ~2/3 of tasks the 27B failed and ~1/7 of
  those it solved: hardness screens select for specification gaps.
- Working hypothesis: a task that is hard *and* specified needs (a) evidence that each tested behaviour is derivable from the
  instruction alone and (b) hardness coming from breadth/algorithm, not from omissions.

## T+6 Plan: four generation methods, run in parallel on DeepSeek
- A1 (control): recipe 1's `cli_prompt_hard` unchanged (ticket -> program -> scenarios in one call).
- A2: "program first, ticket last, rule-tagged": the model writes the reference with `# R<n>` tags at every decision, then
  the fixtures, then the ticket LAST as the normative description of the tagged rules + explicit "Input guarantees".
- B: optimisation tasks checked by a PUBLIC scorer (/work/contract.py) - no exact-output comparison, any optimal plan passes.
- C: performance tasks with a PUBLIC normative slow baseline (/work/baseline.py) and a stated time limit.
Checks (all methods): harness admission; per-case blind-solver coverage (N independent DeepSeek solves from the public files
only; a test case no blind solver reproduces is evidence of a gap -> prune the case or fix the ticket); own judge on DeepSeek
with a prompt that mirrors the current judge bullet; Qwen3.8-27B agent attempts via the harness.

## T+10..18 min — first generation results
- A2 single-call prompt (PROGRAM, SCENARIOS, TICKET-last in one completion): 13/13 drafts stopped after the PROGRAM
  section (finish_reason stop, ~6.1k tokens). Did not work as one call -> switched to two calls (gen2.py: call 1 =
  rule-tagged PROGRAM + SCENARIOS, with a continuation call when SCENARIOS is missing; call 2 in a fresh context writes
  the TICKET from program + fixtures).
- plan/perf prompts (CONTRACT/BASELINE first): with thinking budget 4000 the reasoning is cut and spills into the answer;
  the first section then arrives as a fenced block without its `=== X ===` marker (11 of first 21 drafts) or with no
  markers at all (6 of 21). Fix: parser salvages the last fenced block before `=== PROGRAM ===` as the first section;
  regenerations use a larger thinking budget.
- First-pass packaging failures are mostly reference bugs found by the built-in cross-checks: perf "baseline and fast
  program disagree" / fast program > 9 s; plan "reference loses to planted witness" / "independent objective disagrees".
  Repair loops started (Qwen first round, DeepSeek rounds 2-3), with method-specific repair prompts.
- Admission batch 1: 17/17 candidates admitted (A1 + perf).
- First blind result: perf `path-palette-audit` solved blind by DeepSeek twice with ~1.5k tokens -> some perf tasks are
  trivial; need the blind screen for perf as well.

## T+18..33 min — pipeline running end to end
Stages now running as background loops (all in /tmp/forge):
- gen.py (A1 control, plan, perf) / gen2.py (A2 two-call) -> raw drafts; package.py / package_plan.py -> candidates
  (reference run in docker freezes expected outputs); repair.py (DeepSeek, up to 3 rounds; method-specific prompts).
- admloop.py: harness check_tasks.sh on every new candidate digest (batches of 40).
- blind.py: N one-shot programs per candidate written from PUBLIC files only (DeepSeek thinking x3, Qwen x2), each
  checked per test case (casecheck.py) -> cov/<slug>.<engine><i>.json.
- prune.py (new, test-side fix): cases no blind solver reproduces are withheld from grading (keep-list wrapper appended
  to tests/cases.py + expected.json filtered); candidate marked gap if < 8 cases remain or the worked example is not
  reproduced. Perf tasks are never pruned (public baseline is normative).
- spec.py (new): own judge (judge_prompt3 mirrors the current judge bullet; gets per-case coverage evidence) ->
  rejected -> instruction rewrite from findings (tests/reference untouched) -> blind + prune + judge again (2 rounds).
- agrun.py: Qwen3.8-27B agent attempts through the harness sampler (seeds 1,2) -> ag/<slug>.<seed>.<run>.json.

Measurements so far:
- Throughput: DeepSeek saturated (256 running + ~100 waiting, ~9k tok/s, 12.6M tokens in 30 min). Qwen mostly idle
  (3.2k tok/s at 69 running) -> moved nothing but blind/agent work there; Qwen repairs were too slow (0 finished in 6 min).
- Qwen one-shot blind solves WITH thinking: 49 of 52 ran into the 26k-token cap without emitting code (thinking never
  stops) -> useless as a signal; switched to non-thinking one-shot (15k cap).
- Admission: 53/53 candidates admitted in the first three batches (packager's own checks already catch failures).
- First-pass packaging yield (before repair): A1 24/124 drafts, A2 2/4, perf 5/74, plan 0/47.  Perf and plan fail on
  the built-in cross-checks (fast != baseline, reference loses to witness) = reference bugs, not format problems.
- Raw blind coverage (DeepSeek, 2 solves each) on the first 28 candidates: A1 spreads from 0/17 to full; 4/4 perf
  candidates fully solved blind by DeepSeek; 27B agent solved the first perf task 2/2 in ~5 min.

## T+33–56 min

- **First valid delivery at T+47 min**: 174 admitted candidates copied to `/app/output/tasks` (`check_submission.py`: 174 folders, 174 format_ok).
  `deliver.py` had to be changed: `/app/output/tasks` cannot be renamed (overlay lower layer, EXDEV), so it now syncs entries in place.
- **Plan family, old acceptance ("score must equal the reference's optimum")**: 55 drafts, 44 repair calls, **0 candidates**.
  Errors: reference loses to a planted witness 22, independent optimum disagrees 15, other 15. DeepSeek cannot write exact optimisers reliably.
- **Plan family, new acceptance (B2, "explicit target")**: every instance carries `target` = the score of the reference's own plan; a plan
  passes when the public scorer accepts it with score <= target. No exact reference needed, nothing hidden: scorer and threshold are public.
  Repackaging the same 57 drafts gave **13 candidates at once**, all 13 admitted (oracle 1,1; nop 0,0). First Qwen one-shot blind solves:
  4 of 10 pass all instances (some are trivially easy, e.g. 793-token solution), 6 fail. Repair loop restarted with a prompt for the new scheme.
- **Perf family**: 76 drafts -> 16 candidates (4 dropped: repair removed the slow baseline and left a trivial task) -> 12. Blind DeepSeek 13/20,
  27B agent 4/4 resolved on the two tried. Easy; not pursued.
- **Own judge, first pass** (DeepSeek, judge_prompt3 + coverage evidence), 56 verdicts: 9 accept, 42 reject, 5 unparsed.
  A1 7/39 accepted at first text, A2 0/4, perf 2/3. The findings are concrete (rule X says A, expected output shows B; reference does C that no
  rule states). The judge is stricter than the real one was on recipe 1 (about 60% accepted overall there).
- **Finding: the judge cites cases that are not graded.** Pruning by a keep-list wrapper leaves the withheld cases in `tests/cases.py`.
  Of 30 rejected pruned candidates, 21 had at least one finding about a withheld case (65 of 144 findings cite withheld cases, 36 cite graded ones).
  Part of that was my own evidence section (it listed withheld cases as "reproduced by 0"), but a judge that reads the generator sees them anyway.
  Fix: **materialise** the graded cases as data (`tests/cases.json[.gz]` + a 30-line loader), so withheld cases are no longer in the task at all.
  49 pruned candidates converted (0 failures); admission re-runs automatically. Evidence section now lists graded cases only.
- Spec loop restarted with: retry of unparsed verdicts, hard-class first (no Qwen one-shot pass), up to 2 fix rounds, no new fix after T+115 min.
- 27B agent attempts so far (raw texts, before prune/fix): A1 9 resolved / 20 finished, A2 0/1, perf 4/4. Attempts take 5–32 min each.
  `xlsx-shared-formula` (blind solvers reproduce only 3 of 19 cases, class "gap") was solved by the agent 2/2: one-shot blind coverage
  under-estimates what an agent with a shell can determine, so "gap" is not proof of an unstated rule.
- DeepSeek queue: 256 running + 150–200 waiting the whole time (FCFS), about 4 min wait per call. Candidates: A1 142, A2 84, A3 3, perf 12, plan 13.

## T+56–66 min — pruning reconsidered (important)

- 27B agent results on RAW texts (r01/r02, finished attempts so far) split cleanly by blind-coverage class:
  * class "covered" (every case reproduced by >=1 one-shot blind solver): **7 of 8 attempts resolved**;
  * class "pruned" (some cases reproduced by no blind solver; run here with ALL cases graded): **0 of 10 resolved**;
  * class "gap": braid-diff3 0/1, xlsx-shared-formula 2/2.
  So nearly all of the 27B's failures sit on cases no one-shot solver reproduces. Removing those cases (method P as first built)
  removes the hardness together with the possible gaps: 51 of 66 pruned candidates had a pruned test set that at least one blind
  solver passes completely (full_after >= 1), and by recipe 1's calibration the 27B solves such tasks 73–91% of the time.
- Expected-count arithmetic per task (P(27B <=2/4) x P(judge accepts)):
  raw gap-hard ~0.9 x 0.33 = 0.30 (recipe 1's judge numbers); pruned-to-blind-solvable ~0.2 x 0.8 = 0.16; restored + instruction
  fixes ~0.6 x 0.45 = 0.27 (guess). Pruning everything is the worst of the three unless pruned versions stay hard.
- **Policy change (P'):** prune uncovered cases only when the remaining test set is still failed by every blind solver
  (full_after = 0: "hard-and-covered", 15 candidates). Otherwise keep every case (new status `kept-hard`) and let the judge+fix loop
  state the missing rules; at the end, judge-guided pruning (P2) removes only uncovered cases the final verdict still cites.
  `restore.py` rebuilt the full fixture set for 50 candidates (instruction rewrites kept; coverage records un-carried).
- Paired measurement launched (r03): the PRUNED versions of 48 of those candidates (26 have raw-text attempts in r01/r02), 2 seeds.
- Blind solves are now gated: a rewritten instruction is judged at once and blind-solved only when its text is final
  (judge accept, or fix rounds used up). Saves DeepSeek on intermediate texts; judge round after a fix comes ~6 min later instead of ~20.
- Judge after one fix round so far: 6 accept / 13 reject (first text: 9/42). Some repeat findings are judge noise
  (it mis-simulates the reference and claims expected.json contradicts it).

## T+66–84 min — measurements by coverage class, near-duplicate screen, method M (case mining), more plan tasks

**27B agent on RAW (first) texts, runs r01 + r02** (2 seeds, 100 steps; both runs were cut at 50 min wall clock, so
only finished attempts are listed; r01 finished 20 of 34 attempts, r02 25 of 118 — attempts still running at the cut are
unknown and are NOT counted as failures). Class = coverage class of the candidate (snapshot `prune_snap_pre_mine`):

| class | attempts finished | resolved |
|---|---|---|
| covered, some blind solver passes everything (A1) | 17 | 14 |
| covered, blind pass (perf) | 5 | 5 |
| kept-hard (uncovered cases, nobody passes) | 12 | 0 |
| pruned, nobody passes after pruning | 3 | 0 |
| covered, nobody passes everything | 1 | 0 |
| gap | 2 | 2 (one task, both seeds) |
| no coverage yet | 4 | 0 (1 unfinished-other) |

So a blind full pass predicts a 27B solve (19/22 = 86%) and "no blind solver passes everything" predicts a 27B failure
(1 task solved out of 9 tasks seen). Finished attempts are biased towards quick solves, so the true solve rate of the
hard classes is not higher than shown.

**Own judge by class** (latest verdict per candidate, `jtab.py`): plan (B2) 16/19 accepted; covered-nopass 6/10;
covered-pass 9/38; pruned 3/15; kept-hard 5/48; gap 3/29; no coverage 0/8. By text version: A1 first text 15/112,
after one fix 3/14; A2 first text 3/43, after one fix 2/2; perf 4/9; plan first text 15/19.
First-text findings (472): "reference contradicts the text" 285, "unstated default/edge behaviour" 242,
ordering/tie-break 88, input shape 61, rounding/format 37, error text/exit status 25 (keyword match, overlapping).

Reading: the two classes that are both hard for the 27B and acceptable to the judge are (a) plan tasks with an explicit
target (B2) and (b) "hard-and-covered" CLI tasks. kept-hard/gap tasks are hard but my judge rejects ~90% of them.

**Near-duplicate screen** (`final.py`): TF-IDF cosine over ticket text, 3 nearest neighbours, threshold 0.33 ->
21 candidate pairs among 372 admitted; a 27B same-core-problem call confirmed 1 pair (unicode-bidi-logical / seam-bidi).
The lower-ranked member is dropped.

**Method M — adversarial case mining with a coverage guarantee** (`mine.py`, started T+78): for a candidate whose cases
are all covered and that some blind program passes in full (the easy class, 99 eligible), one DeepSeek call writes 18
extra fixtures aimed at rule interactions; the reference gives the expected results (a case is dropped if the exit
status differs from what the writer predicted, if the reference crashes, or if it is not deterministic); the STORED
blind programs are run on the new cases; a case is added only if at least 1 (3 programs) or 2 (>=4 programs) blind
programs reproduce it AND at least one so-far-perfect program fails it.
First batch (old rule: any failing program, 23 tasks finished): 7 run failures (generated code lacked imports — fixed
by prepending imports and re-running the saved code), 4 with no valid case (wrong fixture format — prompt now spells
the format out), 6 where all 3–4 programs pass every new case (nothing to add), 12 with cases added, but only 3 of
them lowered the number of perfect programs (filter-transfer-cancel 1->0, mount-namespace-view 1->0,
cargo-features-v2 3->2). Rule tightened to "a so-far-perfect program must fail the case" and restarted at T+83.

**More plan (B2) tasks**: only 58 plan briefs existed, all used (26 candidates). 141 new plan briefs written by the 27B
(3 per domain area, 47 areas, `expand_plan.py`, <1 min) and sent to DeepSeek with the plan prompt at T+81 (141 calls).
A3 generation (74 drafts so far) and the A1/A2 repair loops were stopped to free DeepSeek slots.

**Delivery 3** at T+83 min: 370 folders, check_submission 370 format_ok.

## T+84–100 min

**Plan B2 pass-condition note.** Own-judge rejections of plan tickets mostly said "the ticket says the plan must be optimal, the
check only asks for score <= target". `package_plan.py` now inserts a fixed note after the title: a plan passes when
`/work/contract.py` accepts it and its score is not worse than the per-instance `target`; "optimal/minimum" in the body is the goal,
the applied check is the one under "Acceptance". Applied to the 26 existing plan candidates too (old text kept in `history/`), all
re-admitted.

**Agent capacity.** With 215 Qwen streams (agents + blind solves) the r03 agents were at steps 2–15 after 27 minutes. Stopped r03
(paired pruned-vs-raw measurement; 0 attempts recorded, so that comparison is not measured), lowered Qwen blind solves from 64 to 28
workers, removed 116 orphaned `synthetic-rollout-*` containers left by r01–r03. r02 ended on its 50 min timeout with 25 of 118
attempts finished; unfinished attempts are not counted as failures. Finished attempts are therefore biased towards quick outcomes.

**27B on raw first texts, r01+r02, finished attempts only (classes from the pre-mining snapshot):**

| class | attempts | resolved |
|---|---|---|
| covered, some blind program passes all | 22 | 19 |
| covered, no blind program passes all | 2 | 0 |
| kept-hard | 12 | 0 |
| pruned, none pass | 3 | 0 |
| gap | 2 | 2 (one task) |
| no coverage yet | 4 | 0 (1 unfinished) |

So the blind-solver signal ("some one-shot program passes every case") predicts a 27B solve well (19/22), and its absence predicts
failure (0/17 over kept-hard, pruned-nopass, covered-nopass).

**Method M (case mining) after the selection-rule change** (a new case must be failed by at least one so-far-perfect blind program
and reproduced by at least 2 blind programs, or 1 when fewer than 4 exist): 130 candidates processed; 26 had cases added (113 cases);
7 have no perfect blind program left, 7 have fewer; 101 "none" (no qualifying case: every blind program passes the new cases, or the
new case is reproduced by too few), 2 run failures, 1 no code. Yield about 5% full conversions, about 11% partial. The one-shot
programs that pass the original cases mostly pass new on-ticket cases too: easy tasks are easy because the ticket is small, not
because the test set is thin.

**Plan repair loop had died** at about T+77 (FileNotFoundError race on a progress file); found at T+95, fixed, restarted with 100
workers. Plan candidates went 38 → 58 by T+100 (56 admitted). Plan2 briefs (141, written by Qwen from 47 areas): 138 drafts so far.

**Admission failures at the current digest (not delivered, not fixed):** clover-wheel, cutting-stencil-reuse, fontconfig-match,
getopt-response, mail-alias-expand, maven-snapshot-resolver, odt-list-numbering, outline-drawing-anchor, pptx-slide-clone,
tmpfiles-reconcile, unit-dropin-merge (oracle fails after a prune/mining/materialisation change or flaky reference).

**Runs started:** r04 (25 hard-and-covered / pruned-nopass tasks × 2 seeds), r05 (26 plan B2 tasks × 2 seeds), r06 (9 mined tasks
× 2 seeds). r04 first three results at T+100: 1 resolved (interval-uniqueness), 2 failed.

**Ranking priors updated** (`final.py`): P(hard) per class from the r01/r02 table (covered-pass 0.10, covered-nopass 0.55,
pruned-nopass 0.6, kept-hard 0.85, gap 0.8, plan 0.4 or 0.15 when a Qwen one-shot passes, nocov 0.45); P(judge accepts) per class
from recipe 1's rates (1/3 for 27B-failed, 6/7 for solved) moved by my own judge's verdict. Expected count of the current pool by
these numbers: about 75 of 357 (a model, not a measurement).

## T+100–106 min

- **Plan instances stored as data (`plan_mat.py`).** Own-judge rejections of plan tasks at the current text (5 of 16) were mostly
  "target X is impossible / the generator says the optimum is Y": the model-written `tests/cases.py` carries working-out comments
  and `opt` fields that disagree with the stored targets (e.g. dependency-graph-toposort: comment "optimal is 10 steps=4", target
  [7,2] from the reference's real plan). All plan candidates converted: `tests/instances.json` (name + input per graded instance),
  loader `tests/cases.py`, `objectives.json` without "skip" entries; determinism checked by dumping twice. 54 converted, 0 skipped;
  admission batch 73: 40 of 40 re-admitted. Blind records carried over (same instances, same targets).
- r05 first results: 2 plan tasks resolved by the 27B (lineage-anchor-selection, pattern-codebook-switch; 20 min each).
  r04 so far: capped-cache-pins 0/2, crc-graded-recovery 0/1, roff-table-layout 0/1, interval-uniqueness 2/2, lenslet-period-unmix 1/1.
- Own judge on current texts at T+104: kept-hard 21/39 accepted (was 5/48 on mostly first texts at T+80) — the rewrite loop moves
  the hard class; gap 10/34; covered-pass 14/32; hard-and-covered 7/9 (+1/5 mined); pruned-none-pass 7/15.
- **Delivery 4 at T+106 min: 400 folders** from a pool of 430 admitted; 2 near-duplicates dropped (unicode-bidi-logical/seam-bidi,
  dependency-graph-toposort/saga-compensation-topo; 36 similar pairs checked). 69 plan tasks in the delivery. From here on the pool
  exceeds 400 and the ranking decides which easy, judge-rejected tasks are left out.

## T+106–122 min

- **r05 (plan B2) first finished attempts: 8 of 8 resolved on plan tasks where a blind one-shot program reaches every target**
  (lineage-anchor-selection 2/2, instruction-cover-emitter 2/2, font-axis-sampler, widebus-lane-training, ...), 2 of 2 on a task
  with no blind program. No finished attempt yet on a plan task where the blind programs miss a target. So a blind pass predicts a
  27B solve for plan tasks as well (also a DeepSeek-only pass: font-axis-sampler and widebus-lane-training had qf=0, df=1).
  Ranking changed: plan with any blind pass -> P(hard) 0.15; plan with >=2 blind programs and no pass -> 0.5; otherwise 0.4.
- r04 (hard-and-covered / pruned-none-pass): capped-cache-pins 0/2, crc-graded-recovery 0/1, roff-table-layout 0/1 failed;
  interval-uniqueness 2/2, iso-directory-relocation-check 2/2, lenslet-period-unmix 1/1 resolved. "No blind program passes all"
  with only 1–3 blind programs is a weaker hardness signal than "uncovered cases" (kept-hard 0/12).
- **Plan instances as data**: 100 converted; 2 failed admission in the converted form (pattern-codebook-switch,
  iso9660-journal-replayer) and were put back (`plan_unmat.py`). Own judge on plan candidates judged before and after: rejected ->
  accepted 5, accepted -> accepted 11, rejected -> rejected 1, accepted -> rejected 1 (T+112).
- **P2 run at T+115** (after the rewrite deadline), with the added P' condition (skip when a blind program passes the remaining
  set): 20 pruned, 4 skipped. 4 of the 20 failed admission after P2 (marsh-viewmaint, clover-wheel, getopt-response,
  pptx-slide-clone) -> tests restored (`p2_restore.py`). Cause found: `matlib.materialise` dumps the generator without
  PYTHONHASHSEED=0; generators that depend on hash order then yield other procedural cases than the ones the expected results
  were captured for. Three of the four were failing admission before P2 already (same cause at an earlier materialisation or a
  reference that is not deterministic); 8 further candidates fail admission with untouched tests (fontconfig-match,
  ignore-index-walk, mail-alias-expand, ...): the reference's output differs from the captured expected result on a
  procedural fixture, i.e. the admission check is doing its job. Not repaired.
- Own judge on the P2 form so far: 0 accepted / 8 rejected -> P2 does not rescue rejections (the judge finds other items).
- Mining ended at T+110: see the table in REPORT 3.1 (table 3.5).
- Plan second wave: 141 briefs -> 141 drafts -> 70 candidates after repairs (first wave 31 from 58 briefs).
  Plan candidates: 101, 97 admitted. Blind: 47 with a full pass (easy), 22 without, 28 no blind program yet.
- Qwen blind solves switched off at T+110 (ctl j=0) to give the agent runs the server; agents still slow (most attempts
  need > 40 min; r05 has 20 attempts still in their first long generation).

## T+122–125 min

- P2 form re-judged so far: 0 accepted / 8 rejected. The new rejections name another uncovered case of the same kind (the judge
  gives one example per finding) or a contradiction inside the text. One pass keyed on case names removes too little.
- `report_tables.py`: the by-text-version table now counts the latest verdict per candidate and version (it counted every verdict
  before, so candidates re-judged after a test change were counted twice). Plan first texts: 43 of 89 accepted (the 26/37 at T+104
  was the first wave only; second-wave tickets and the data-form instances are judged more strictly); plan at the final text 51/68.
- `verify_delivery.py`: every delivered folder must be byte-identical to its candidate (directory digest) and that digest must have
  an ok admission record; also re-checks the per-folder limits and the single FROM line.
- **Delivery 5 at T+124.5 min: 400 folders** (pool 464 admitted, 2 near-duplicates dropped, 62 lowest-ranked left out: 44
  covered CLI tasks with a blind full pass, 19 plan tasks with a blind pass, 6 solved by the 27B in my runs).
  `verify_delivery.py`: 400 of 400 ok.

## T+125–143 min — freeze, delivery 6, final tables, what the agent runs say

* **Freeze at T+128.9 min** (`freeze.sh`): generators, repair loops, packagers, own judge, blind solves, pruning
  watcher, mining and plan conversion stopped. Left running: admission loop and the agent runs r04, r05, r06.
* Admission flush: the last 4 pending candidates were not picked up (the loop waits for 8 pending) — `ctl/adm_flush`
  added. Final pool: **475 admitted** candidates (367 CLI/perf + 108 plan). 11 CLI candidates fail admission with
  untouched or restored tests (reference output differs from the stored expected result) and are not delivered.
* **Delivery 6 at T+132.9 min**: 400 folders from the 475; near-duplicate dropped: `dependency-graph-toposort` (pair
  with `saga-compensation-topo`). `verify_delivery.py`: 400 of 400 folders identical to their candidates and admitted
  at that digest; `check_submission.py`: 400 folders, 400 format ok.
* Final frozen tables (REPORT 3.1). Own judge, first text → current text: A1 22/153 → 63/141; A2 21/108 → 46/101;
  A3 15/52 → 26/51; perf 5/11 → 8/11; plan 54/101 → 63/94. Draft statements that did not survive the final numbers
  and were rewritten in the report: "A2 first texts are accepted at the same rate as A1" (14% vs 19%, A3 29%);
  "A3 has a lower packaging yield than A2" (57% vs 52%); "rewrites do not raise blind-solvability" (see next item);
  "plan tasks are the hard-and-specified class" (see below).
* **Rewrites cost hardness.** 29 rewritten candidates have at least 2 blind programs on both the first and the
  current text: a blind program passed everything on 3 of them at the first text and on 12 at the current text
  (A1 2→3 of 10, A2 1→5 of 9, A3 0→3 of 9, perf 0→1 of 1). So the loop that lifts own-judge acceptance of the hard
  classes to about half also turns about a third of them into tasks a one-shot program solves.
* **P2 final**: 20 pruned, 4 skipped by the P′ condition, 4 failed admission and restored, own judge on the P2 form 2
  accepted / 13 rejected. Did not help (the judge names one example case per finding; the next verdict names another).
* **Plan B2 against the 27B (r05)**: every finished attempt resolved its task (15 of 15 at T+139, 17 of 17 at T+141),
  including 1 of 1 on a task where every blind program misses a target and 3 of 3 on tasks without blind programs.
  I had ranked the plan tasks without a blind pass high (class value 0.4–0.5). That is not supported: the class is
  specified but easy as generated. For the final ranking the plan class values go down (0.2 without a blind pass,
  0.05 with one), which puts blind-pass plan tasks below blind-pass CLI tasks (27B 19 of 22 on those).
* **r04 (hard classes after rewriting)**: hard-and-covered 8 of 16 finished attempts resolved (3 of 8 tasks never
  solved); pruned-none-pass 3 of 8 (4 of 6 tasks never solved). On raw first texts the hard classes were 0 of 17.
  So "no blind program passes" is a much weaker hardness guarantee against the agent than the raw numbers suggested,
  and the rewritten texts are easier than the raw ones. Still the best classes I have (0.5 per attempt → counts with
  probability 0.69).
* **r06 (mined)**: no-blind-pass-after-mining 0 of 2 finished attempts resolved (1 task); still-passed 3 of 6.
* What the wall clock cut: model turns in saved trajectories — finished attempts took 13–34 (r04), 11–46 (r05),
  14–24 (r06) turns; cut attempts had at most 37 / 29 / 23 turns, many still at turn 2–3, none near the 100-turn
  limit. The cut attempts were starved for model time, not long struggles.
* Written at T+8528s. Remaining: final ranking + delivery after r05 ends (02:04 UTC), final report build, code copy.

## T+143–152 min — last agent results, final delivery (delivery 7), shutdown

* r04, r06 and r05 ended at their wall-clock limits (01:53, 01:55, 02:04 UTC). Final finished attempts: r04 24 of 50
  started, r05 22 of 52, r06 8 of 18.
  - r05 (plan B2): **22 of 22 finished attempts resolved** (13 tasks, none unsolved): 17 of 17 on tasks with a blind
    pass, 2 of 2 on tasks where every blind program misses a target, 3 of 3 on tasks without blind programs.
  - r04: hard-and-covered 8 of 16 (3 of 8 tasks never solved); pruned-none-pass 3 of 8 (4 of 6 never solved). Split by
    rewrite: 7 of 13 on tasks whose instruction was rewritten, 4 of 11 on tasks never rewritten — so the agent solves
    part of these classes without any rewrite.
  - r06 (mined): 0 of 2 where no blind program passes after mining; 3 of 6 where some still do.
* The sampler leaves its containers behind when a run is cut: 74 `synthetic-rollout-*` containers and 2 hung capture
  containers of my packager were still up after the runs. Removed them (`docker rm -f`); only the substrate's
  `pypi` and `aptcache` containers remain. Model servers untouched.
* **Final ranking change**: plan class values lowered (`final.py` defaults now 0.2 without a blind pass, 0.05 with
  one) and "only solves observed" can no longer raise a task above its class value. Effect: the 72 blind-pass plan
  tasks fall outside the cap; all admitted CLI/perf tasks except the 2 lowest-ranked and 1 near-duplicate are in.
* **Delivery 7 at T+150.2 min (02:05:26 UTC) — final**: 400 folders = 364 CLI/perf + 36 plan. By class: kept-hard 80,
  gap 46, pruned-none-pass 31, hard-and-covered 29, blind-pass CLI/perf 157, no coverage record 21, plan 36.
  Own judge at the delivered texts: 159 accepted, 159 rejected, 82 not judged.
  `verify_delivery.py`: 400 of 400 folders identical to their candidates and admitted at that digest, nothing else
  under /app/output. `check_submission.py`: {"folders": 400, "considered": 400, "format_ok": 400, "ignored_beyond_cap": 0}.
  The ranking model's sum over the delivered set is 89.0 (it was 95.3 for delivery 6 under the old plan values);
  this is a model output on small samples, not a measured or expected score.
* Honest summary of the research question: I did not find a method that is both clearly hard for the 27B and clearly
  specified. Per-case blind coverage is a good predictor of 27B outcomes on raw texts and a useful input to the
  judge and the rewrite loop; the rewrite loop lifts own-judge acceptance of hard tasks from about a tenth to about a
  half but makes about a third of them blind-solvable; explicit-target plan tasks are well specified and were solved
  in every finished attempt; case mining converts about 6% of easy tasks; judge-guided pruning did not help.
* REPORT.md rebuilt after delivery 7 (all five sections + appendix); code copied to code/. Written at T+9167s.
