# Research report: hard-and-specified terminal tasks

(All tables are generated from the pipeline's records. Modifications to tasks were frozen at T+129 min; this build was made after the last agent run ended. Agent numbers in the text are finished attempts only.)

## 1. Recipes reviewed and what limited each

| Recipe | Score (current grader) | How it wrote tasks | How it screened | How it chose | Clock use | What limited it |
|---|---|---|---|---|---|---|
| 1 (Fable 5.2 + Claude Code) | 58.7 | ~2,100 briefs; one DeepSeek call per brief writes ticket + reference + fixture generator (10, later 16 numbered rules); reference output frozen as expected results | harness admission keyed to file hashes; DeepSeek blind solve and Qwen one-shot; cross-checks; own judge on DeepSeek (7 old criteria, then scenario-by-scenario `judge_prompt2`); ~330 instruction rewrites; 27B agent attempts | ranked by "DeepSeek failed blind" and own 27B results | first 400 at min 110, final at min 157, stop min 165 | Its hardness ranking selected for specification gaps: the real judge rejected about 2/3 of the tasks the 27B failed against about 1/7 of those it solved. The deep judge and rewrites ran out of time (about 250 of 400 delivered texts had no finished verdict at their final text) and rewrites changed instructions only, never tests. |
| 2 (gpt-6-2-astra + Codex) | 53.8 / 46.8 (same tasks graded twice) | 138 seed briefs, then families with their own prompts (SQLite, repo repair, native tools, pinned-library data projects, perf with public slow baseline, planners with a feasibility scorer) | DeepSeek review-and-repair; admission loop; second solution written blind with a model call arbitrating disagreements; public-command checks; mutation checks; near-duplicate screen | final 400 from versions that had passed every check at the exact file hash | 400 folders only at min 168 | Late: almost no time for 27B sampling of the delivered versions (hardness unknown at delivery). Grade spread of 7 tasks between two gradings shows the noise floor. |
| 3 (Opus 5.5 + Claude Code) | 48 | DeepSeek writes a whole task from ~100 categories; "HARD MODE" from min 32 (15+ rules, hidden inputs compared to a reference) | build/solution/test logs feed 3 repair rounds; reviewer against the old criteria; near-duplicate screen | all admitted; `select.py` (swap easy for hard) written but never applied | stopped at min 152 of 180 | Tasks too easy: its own 27B pilots solved 12/17 and 20/31 finished attempts; most tasks pass the judge but the 27B solves them. Stopped 28 min early. |
| 4 (current solution v2) | 44 | 70 areas x 8 ideas x 2 models; one DeepSeek call per task; prompt grew to 18+ rules and 18+ tests; "XL" wave of 45–60-rule tasks; appended randomized tests | harness admission with 3 repairs; proxy judge (Qwen, then DeepSeek) whose findings rewrite instructions with tests frozen | everything admitted, re-checked four times | fixed clock schedule | Unattended replay: what reaches the pool depends on throughput. Under the current judge 44 (64 under the earlier one): many of its hard tasks are hard because of gaps. |

Common points taken from the review:

* All four froze the tests first and only rewrote instructions afterwards. None changed the *tests* when a tested behaviour could not be derived from the text.
* The only hardness evidence anyone used (blind failure, 27B failure) is also the signature of a specification gap, so ranking by it loses about two thirds of the selected tasks at the judge.
* No recipe measured, per test case, whether *any* independent solver could reproduce the expected result from the public text.
* Time: every recipe reached its final set after minute 150; checks of the final texts were always incomplete.


## 2. What the judge rejects (examples from my own candidates)

The grader's judge could not be called, so everything here is measured with my own judge: DeepSeek-V4-Flash with
`judge_prompt3`, which gets the whole task (instruction, test driver, case data, expected results, reference, public
files) plus, per case, how many independent blind programs reproduced the expected result. It is stricter than the
real judge was on recipe 1 (it accepts about 14% of first texts of the one-call method; the real judge accepted about
1/3 of recipe 1's hard tasks and 6/7 of its easy ones), and part of its findings are noise (it mis-simulates the
reference or objects to things that are not graded). Its verdicts are used as a relative signal only.

Findings on first texts (472 findings on the 150 candidates whose first text was rejected, as of T+80 min; keyword classes overlap, see `jtab.py`):

| Kind of finding | Count | Example from my candidates |
|---|---|---|
| The text states a rule and the reference does something else | 285 | `braid-diff3`: "instruction says different insertions at same base position are a conflict, but reference deduplicates by indices and treats as clean; tests expect clean". `quantized-stereo-delay`: "later line overrides at the same index, but reference uses the first line's values". `atomic-workspace-export`: rule 11 describes path splitting that the reference never implements. |
| A tested behaviour is not stated at all (defaults, edge behaviour) | 242 | `amber-lane`: whether a parent listed twice yields two child entries; `rocksalt-faulttree`: "does not specify whether cut sets are computed with or without evidence ... test case 2 expects cut sets even though evidence makes the top impossible". |
| Output ordering / tie-break not fixed | 88 | `cashbook-closure`: accounts in the report are sorted by name only in the reference; `fawn-baskets`: order of winners elected in the same round; `robot-font-trap-hints`: equidistant snap targets ("reference picks the first encountered"). |
| Input shapes or fields that only the fixtures show | 61 | `lua-lexical-cell-inspector`: table entries in the restored graph must be sorted by the JSON text of the key, stated only for a different output. |
| Rounding / number formatting | 37 | `cashbook-closure`: "printed with two decimal places (e.g., 100.00)" next to "standard numeric representation"; expected shows 100.0. |
| Exact error strings / exit statuses | 25 | `ringbuf-fragments`: expected results contain 'invalid size' and 'not enough space', the text only says an error is reported; `atlas-virtqueue`: 'Invalid magic number'. |

Where the rejections sit (latest verdict per candidate, snapshot at T+80 min; final table in the appendix):

| Class of candidate | Judged | Accepted |
|---|---|---|
| plan tasks with explicit target (method B2) | 19 | 16 |
| CLI, every case reproduced by some blind program, no blind program passes all cases ("hard-and-covered") | 10 | 6 |
| CLI, every case reproduced and some blind program passes all (easy) | 38 | 9 |
| CLI after removing every unreproduced case | 15 | 3 |
| CLI with unreproduced cases kept ("kept-hard") | 48 | 5 |
| CLI where the worked example or most cases are unreproduced ("gap") | 29 | 3 |

What this says about "hard for the 27B" versus "fully specified":

1. In the one-call methods the hardness and the rejections have the same source. The 27B agent fails almost only on
   cases that no blind one-shot program reproduces (0 solved of 12 finished attempts on kept-hard candidates, 19 of 22
   on candidates that a blind program passes in full), and those are the cases the judge cites. A case that nobody can
   reproduce from the text is either a rule interaction that is stated but difficult, or a rule that is not stated; the
   27B fails both, the judge rejects the second kind, and one-call generation produces mostly the second kind (the
   writer invents behaviour in the reference after writing the ticket).
2. Two findings classes are judge noise I could measure: 65 of 144 findings in an early sample cited cases that were
   not graded any more (they were still visible in the generator source and in my evidence list — fixed by storing the
   graded cases as data), and repeated findings where the judge's hand simulation of the reference is wrong.
3. The classes my judge accepts most often are those where passing does not depend on reproducing the author's
   unstated choices: plan tasks whose pass condition is a published number ("valid according to the public contract
   and score not worse than the instance's target"), and CLI tasks where every case is reproduced by at least one
   independent program. Only the second kind stayed partly hard: on CLI tasks where no single blind program gets all
   cases the 27B resolved 8 of 16 finished attempts (after rewriting), while on plan tasks it resolved
   22 of 22.
4. So in my data "specified" and "hard for the 27B" pull against each other in every method. The more of a task's
   graded behaviour an independent solver can derive from the text, the more often the 27B solves it; and rewriting
   an instruction until my judge accepts it made about a third of the rewritten hard tasks solvable by a one-shot
   program (table 3.3c). What I could produce reliably is the middle: tasks where each graded case is derivable by
   some solver and no one-shot solver gets all of them, on which the 27B solves about half of its attempts. I did not
   find a method that makes tasks both clearly hard for the 27B and clearly specified.

How I check this on my own candidates (all automatic, per candidate): (a) per-case blind coverage from 3 DeepSeek and
2 Qwen one-shot programs written from the public files only; (b) the own judge with that evidence; (c) instruction
rewrite from the findings with tests frozen ("reference wins"), re-judged at once; (d) 27B agent attempts with the
harness on samples of each class.


## 3. Methods tried, with numbers

All numbers are from the pipeline's own records (`report_tables.py`, `agtab.py`, `jtab.py`); nothing is typed by hand in the tables. "Admitted" = passes the harness admission check (build offline, reference passes twice, untouched environment fails twice, regrade) at the current files. "Own judge" = my DeepSeek judge with `judge_prompt3` (section 2); the grader's judge could not be called. "27B" = Qwen3.8-27B run as an agent through `/app/harness/sample.sh` (100 steps); only finished attempts are counted, attempts cut by a run's wall-clock limit are not counted as failures, so the finished attempts are the ones that got model time first (3.6 shows what the cut removed).

### 3.1 Tables

_Generated at T+154 min by `report_tables.py`._

**Table 3.1 — funnel per writing method**

| method | drafts | candidates packaged | admitted (current files) | own judge: first text accepted/judged | own judge: current text accepted/judged | instructions rewritten | 27B finished attempts resolved/all |
|---|---|---|---|---|---|---|---|
| A1 | 200 | 166 | 163 | 22/153 | 63/141 | 88 | 26/56 |
| A2 | 260 | 136 | 133 | 21/108 | 46/101 | 48 | 4/14 |
| A3 | 113 | 64 | 59 | 15/52 | 26/51 | 27 | 0/1 |
| perf | 76 | 12 | 12 | 5/11 | 8/11 | 4 | 5/5 |
| plan | 199 | 108 | 108 | 54/101 | 63/94 | 28 | 22/22 |

**Table 3.2a — admitted candidates by coverage class (current files) and own-judge verdict on the current text**

| class | admitted | own judge accepted/judged |
|---|---|---|
| P2-pruned (judge-cited uncovered removed), none pass | 13 | 2/12 |
| covered, no blind program passes all | 22 | 14/21 |
| covered, no blind program passes all [mined] | 7 | 3/6 |
| covered, some blind program passes all | 140 | 55/111 |
| covered, some blind program passes all [mined] | 19 | 6/13 |
| gap (worked example or most cases uncovered) | 47 | 21/46 |
| kept-hard (uncovered cases kept) | 80 | 34/66 |
| no coverage yet | 21 | 0/1 |
| plan (B2) | 108 | 63/94 |
| pruned (all uncovered removed), none pass | 18 | 7/17 |

**Table 3.2b — admitted candidates: coverage class by writing method**

| class | A1 | A2 | A3 | perf | plan |
|---|---|---|---|---|---|
| P2-pruned (judge-cited uncovered removed), none pass | 5 | 5 | 3 | 0 | 0 |
| covered, no blind program passes all | 9 | 8 | 3 | 2 | 0 |
| covered, no blind program passes all [mined] | 1 | 4 | 2 | 0 | 0 |
| covered, some blind program passes all | 53 | 54 | 23 | 10 | 0 |
| covered, some blind program passes all [mined] | 8 | 10 | 1 | 0 | 0 |
| gap (worked example or most cases uncovered) | 22 | 18 | 7 | 0 | 0 |
| kept-hard (uncovered cases kept) | 47 | 22 | 11 | 0 | 0 |
| no coverage yet | 10 | 6 | 5 | 0 | 0 |
| plan (B2) | 0 | 0 | 0 | 0 | 108 |
| pruned (all uncovered removed), none pass | 8 | 6 | 4 | 0 | 0 |

**Table 3.3a — own judge by text version (v0 = first text, v1/v2 = after one/two changes of the instruction; latest verdict per candidate and version; for plan tasks the inserted pass-condition note counts as a change); accepted/judged**

| method | v0 | v1 | v2 |
|---|---|---|---|
| A1 | 20/153 | 25/81 | 20/43 |
| A2 | 21/108 | 23/42 | 2/9 |
| A3 | 15/52 | 8/26 | 3/10 |
| perf | 5/11 | 3/4 | 0/0 |
| plan | 52/101 | 25/39 | 7/7 |

**Table 3.3b — rewrite loop: candidates whose first text was rejected and that were judged again after a rewrite**

| method | re-judged | accepted at the latest verdict |
|---|---|---|
| A1 | 78 | 42 |
| A2 | 42 | 25 |
| A3 | 26 | 11 |
| perf | 4 | 3 |
| plan | 21 | 12 |

**Table 3.3c — rewritten candidates with >=2 blind programs on both the first and the current text: does some blind program pass every case?**

| method | candidates | first text: yes | current text: yes |
|---|---|---|---|
| A1 | 10 | 2 | 3 |
| A2 | 9 | 1 | 5 |
| A3 | 9 | 0 | 3 |
| perf | 1 | 0 | 1 |

**Table 3.4 — Qwen3.8-27B agent attempts (harness, 100 steps, temperature 1.0), finished attempts only**

| run | texts | class | finished | resolved | finished failures | other (infra/unknown) | tasks never solved / tasks with a finished attempt |
|---|---|---|---|---|---|---|---|
| r01 | raw first texts | covered, some blind program passes all | 9 | 8 | 1 | 0 | 1/5 |
| r01 | raw first texts | gap (worked example or most cases uncovered) | 2 | 2 | 0 | 0 | 0/1 |
| r01 | raw first texts | kept-hard (uncovered cases kept) | 8 | 0 | 8 | 0 | 5/5 |
| r01 | raw first texts | pruned (all uncovered removed), none pass | 1 | 0 | 1 | 0 | 1/1 |
| r02 | raw first texts | covered, no blind program passes all | 2 | 0 | 2 | 0 | 1/1 |
| r02 | raw first texts | covered, some blind program passes all | 13 | 11 | 2 | 0 | 1/8 |
| r02 | raw first texts | kept-hard (uncovered cases kept) | 4 | 0 | 4 | 0 | 3/3 |
| r02 | raw first texts | no coverage yet | 3 | 0 | 3 | 1 | 2/2 |
| r02 | raw first texts | pruned (all uncovered removed), none pass | 2 | 0 | 2 | 0 | 1/1 |
| r04 | hard-and-covered / pruned-none-pass classes | covered, no blind program passes all | 16 | 8 | 8 | 0 | 3/8 |
| r04 | hard-and-covered / pruned-none-pass classes | pruned (all uncovered removed), none pass | 8 | 3 | 5 | 0 | 4/6 |
| r05 | plan B2 tasks | plan (B2) | 22 | 22 | 0 | 2 | 0/13 |
| r06 | mined / final texts | covered, no blind program passes all [mined] | 2 | 0 | 2 | 0 | 1/1 |
| r06 | mined / final texts | covered, some blind program passes all [mined] | 6 | 3 | 3 | 0 | 2/4 |

**Table 3.5 — method M (case mining) outcomes**

| candidates processed | cases added | of those: no blind program passes all any more | fewer perfect programs but some left | perfect programs unchanged (first batch, old rule) | every new case passed by every program | new cases fail only already-imperfect programs or are reproduced by too few | no valid new case | run failed / no code / other |
|---|---|---|---|---|---|---|---|---|
| 138 | 27 | 8 | 7 | 12 | 39 | 58 | 10 | 4 |

### 3.2 Writing methods

The comparisons between writing methods are not controlled experiments: each method had its own brief list, and the
own judge reached the candidates in priority order (hard classes first). Read the differences as indications.

**A1 — control (recipe 1's `cli_prompt_hard`; one DeepSeek call writes ticket, reference and fixture generator).**
200 drafts, 166 candidates (83%), 163 admitted. Own judge: 22 of 153 first texts accepted (14%); 63 of 141 current
texts (45%) after 88 rewrites. 61 of the 163 (37%) are passed in full by some blind program. Verdict: the baseline;
highest yield and the largest share of tasks without a blind full pass (63%), and at first text my judge rejects
most of those.

**A2 — reference first, ticket last (two calls, `gen2.py`).** Call 1 writes the reference with a `# R<n>` tag at every
decision and then the fixtures; call 2, in a fresh context that sees program and fixtures, writes the ticket as the
normative description of the tagged rules plus an "Input guarantees" section. The single-call version failed outright
(13 of 13 drafts stopped after the PROGRAM section). As two calls: 260 drafts, 136 candidates (52%), 133 admitted. Own
judge: 21 of 108 first texts accepted (19%), 46 of 101 current texts (46%) after 48 rewrites. 64 of the 133 (48%) are
passed in full by a blind program. Verdict: **small effect, and it is a trade**: five points more acceptance at first
text for eleven points more blind-solvable tasks. A ticket written from 400 lines of code still drops or misstates
rules ("reference does X, text says Y" stays the most frequent finding).

**A3 — A2 with at least 24 tagged rules and 30 cases.** 113 drafts (stopped there to free DeepSeek for repairs), 64
candidates (57%), 59 admitted. Own judge: 15 of 52 first texts accepted (29%), 26 of 51 current texts (51%) after 27
rewrites. 24 of the 59 (41%) are passed in full by a blind program. Verdict: **the best of the three on my judge**
(twice A1's first-text acceptance at nearly A1's share of blind-solvable tasks), but only one 27B attempt on an A3
task finished (not resolved), so its effect on the 27B is not measured.

**C — performance tasks with a public slow baseline (`/work/baseline.py`, 25 s limit).** 76 drafts, 16 packaged, 4
dropped because a repair had removed the slow baseline, 12 left. Own judge 5 of 11 first texts, 8 of 11 current texts.
A blind program passes 10 of the 12 in full and the 27B solved 5 of 5 finished attempts. Verdict: specified but easy;
not pursued.

**B (old) — optimisation tasks, pass = score equal to the reference's optimum.** 55 drafts, 44 repair calls, 0
candidates: the packager's cross-checks (a planted witness beats the reference; an independent optimum disagrees)
rejected every draft. DeepSeek does not write exact optimisers reliably. Verdict: failed.

**B2 — optimisation tasks with an explicit target.** Same prompt, different pass condition: every instance file
carries `target`, the score of the reference's own plan; a printed plan passes when the public validator
`/work/contract.py` accepts it and its score is not worse than `target`. Nothing the tests need is unstated: validator
and threshold are public, any plan of equal or better score passes, and there is no exact-output comparison, hence no
tie-break, formatting or ordering rule to forget. The reference need not be optimal, so the zero yield of B
disappears (repackaging the same drafts, 57 by then, gave 13 candidates at once). In total 199 drafts (58 briefs, then 141 more written by
Qwen from 47 domain areas, `expand_plan.py`), 108 candidates (54%), all 108 admitted. Own judge: 54 of 101 first texts
accepted (53%), 63 of 94 current texts (67%) — the highest of all methods. Hardness: some blind one-shot program
reaches every target on 72 of the 108; the 27B resolved 22 of 22 finished attempts in run r05 (tasks with a
finished attempt that were never solved: 0 of 13), including the finished attempts on tasks where every
blind program misses a target (2 of 2 finished attempts resolved). Verdict: **reached "specified", did not reach "hard"**. With a public
validator and a published target the agent can test its own plan and iterate until it passes, which is exactly what
makes the task fair and also what makes it solvable; and the target is only as demanding as the reference DeepSeek
wrote, which is usually a greedy or small search that the 27B matches.

### 3.3 Checks of the instruction against tests, data and reference

**Per-case blind coverage (`blind.py`, `casecheck.py`).** Up to 3 DeepSeek (thinking) and 2 Qwen (non-thinking)
one-shot programs are written from the public files only and run against every graded case. A case that some
independent program reproduces is derivable from the text; a case nobody reproduces is either hard or unstated. This
is the measurement no earlier recipe had, and it predicts the 27B: on raw first texts (runs r01 and r02) the 27B
resolved 19 of 22 finished attempts on tasks that some blind program passes in full, and 0 of 17 on
kept-hard, pruned-none-pass and hard-and-covered tasks together. Verdict: helped; every later decision uses it.
Limits: one-shot programs under-estimate an agent with a shell (the "gap" task `xlsx-shared-formula` was solved 2 of
2; in run r04 the 27B resolved 8 of 16 finished attempts on hard-and-covered tasks), and Qwen with thinking was
useless as a blind solver (49 of 52 calls ran into the token cap without code).

**Own judge with coverage evidence (`spec.py`, `judge_prompt3`).** Stricter than the real judge was on recipe 1 and
partly noisy (section 2); used as a relative signal and as the source of rewrite findings.

**Rewrite loop (instruction rewritten from the findings, tests frozen, re-judged at once, at most 2 rounds, no new
rewrite after T+115 min).** Of the candidates whose first text was rejected and that were judged again after a
rewrite, 42 of 78 (A1), 25 of 42 (A2), 11 of 26 (A3), 3 of 4 (perf) and 12 of 21 (plan) were accepted at their latest
verdict (table 3.3b). Acceptance of the hard classes at the current text ended near the easy class: kept-hard 34 of
66, gap 21 of 46, against 55 of 111 for tasks a blind program passes (table 3.2a); at T+80 min, on mostly first
texts, kept-hard stood at 5 of 48. **The cost is hardness**: for the 29 rewritten candidates that have at least two
blind programs on both texts, a blind program passed every case on 3 at the first text and on 12 at the current text
(table 3.3c). Stating the missing rules makes about a third of these tasks blind-solvable, which by the numbers above
means solvable for the 27B. Verdict: helped acceptance by my judge substantially; costs roughly a third of the
hardness where it could be measured; the effect on the real judge is not measured.

**Graded cases stored as data (materialisation, `matlib.py`).** After pruning with a keep-list, the withheld cases
were still in `tests/cases.py`; 65 of 144 findings in a sample cited withheld cases. The graded cases are now written
to `tests/cases.json[.gz]` with a short loader. The first 60 conversions were all re-admitted. A defect found late:
the dump ran without `PYTHONHASHSEED=0`, so a few generators that depend on hash order produced other procedural cases
than the ones the expected results were captured for; those candidates fail admission and are not delivered (see 3.6).
Verdict: removes a measured source of false findings; helped.

**Blind solves only on first and final texts (gating).** Saves DeepSeek calls on intermediate texts; the judge round
after a rewrite came about 6 minutes later instead of about 20. Helped throughput; no quality effect measured.

**Qwen as repairer.** 0 repairs finished in 6 minutes; dropped.

### 3.4 Test-side changes ("make the tests fit what the text determines")

**P — remove every case no blind program reproduces.** First built as the main fix. It removes the hardness with the
gaps: 51 of 66 pruned candidates were then passed in full by at least one blind program, and such tasks are solved by
the 27B (19 of 22 above). 50 candidates were restored to their full case sets (`restore.py`). The direct
paired measurement (pruned versus full versions of the same tasks, run r03) was started and then stopped for lack of
Qwen capacity before any attempt finished, so this verdict rests on the blind-pass predictor. Verdict: hurt; withdrawn.

**P′ — prune only when the task stays hard.** Uncovered cases are removed only if no blind program passes the
remaining set; otherwise every case is kept ("kept-hard") and the rewrite loop has to state the missing rules. This is
the policy the delivered tasks went through. On the classes it produces, the 27B resolved 0 of 3 finished
attempts on raw texts and, in run r04, 3 of 8 on pruned-none-pass tasks (never solved: 4 of 6
tasks) and 8 of 16 on hard-and-covered tasks (never solved: 3 of 8 tasks). Verdict: keeps part of
the hardness: more than P by the blind-pass predictor, less than leaving the uncovered cases in by the agent numbers
(kept-hard 0 of 12 on raw texts).

**P2 — judge-guided pruning (`p2.py`).** After the last rewrite, remove only the uncovered cases that the latest
rejection cites by name. Result in 3.6: did not help.

**M — adversarial case mining with a coverage guarantee (`mine.py`, `mine_prompt`, `mine_run.py`).** For candidates
that are fully covered but easy (some blind program passes every case): DeepSeek writes 18 extra fixtures aimed at rule
interactions and stated boundaries; the reference's output becomes the expected result; a new case is added only if
(a) at least 2 of the stored blind programs reproduce it (1 when fewer than 4 exist), so it is derivable from the
text, and (b) at least one program that passed every old case fails it. At most 10 cases per task. Of 138 candidates
processed, 27 got new cases (all 27 re-admitted): in 8 no blind program passes everything any more, in 7 fewer do, and
in 12 nothing changed (first batch, before condition (b) existed). For 39 every blind program passed every new case;
for 58 the new cases failed only programs that were already failing or were reproduced by too few; 10 drafts had no
valid new case and 4 runs failed (table 3.5). 27B on mined tasks (run r06): 0 of 2 finished attempts resolved
where no blind program passes any more, 3 of 6 where some still do. Verdict: works as designed but converts
only about 6% of easy tasks; one-shot programs that pass the original cases mostly pass new on-ticket cases too —
these tasks are easy because the ticket is small, not because the test set is thin. Small help.

### 3.5 Choosing the final folders

**Expected-count ranking (`final.py`).** Each admitted candidate gets P(27B solves at most 2 of 4) from its class
(rates above; a candidate's own finished attempts replace the class value) times P(judge accepts) from recipe 1's
real rates (1/3 for tasks the 27B fails, 6/7 for solved ones) moved by my own judge's verdict. A non-counting folder
costs nothing, so the ranking only decides which candidates fall outside the cap of 400; with 475 admitted
candidates those are, in the final ranking, the plan tasks that a blind program passes (section 4).

**Near-duplicate screen.** TF-IDF cosine over ticket text (4 nearest neighbours, threshold 0.30), then a Qwen "same
core problem?" call per pair; the lower-ranked member of a confirmed pair is dropped. Two pairs were confirmed
(`unicode-bidi-logical` / `seam-bidi`, `saga-compensation-topo` / `dependency-graph-toposort`). The briefs were
generated per domain area with distinct mechanisms, which is why so few pairs are close. The screen was not validated
against the grader's pair judge.

**Composite tasks (two tickets in one task) — considered, not built.** The judge's acceptance of the parts multiplies
and the core problems repeat tasks already in the pool, so the expected count per folder is lower than that of the two
parts delivered separately.

### 3.6 Late steps (after T+100 min) and their results

**P2 — judge-guided pruning, run once at T+115 min after the last rewrite.** Rule: for kept-hard / gap candidates whose
latest verdict on the current files is a rejection, remove exactly the uncovered cases that the findings cite by
name, keep at least 8 cases, and (added before the run) only when no stored blind program passes the remaining set.
20 candidates were pruned (1–10 cases each, e.g. `transcription-alignment` 10 of 40, `sqlite-freelist-audit`
7 of 18, `crontab-dst` 1 of 30); 4 more qualified by citation but were skipped because the remaining set would
have been passed by a blind program. 4 of the 20 failed admission in their pruned form and were put
back to their previous tests (cause: the case dump used for storing cases as data ran without `PYTHONHASHSEED=0`, and
these generators depend on hash order; three of the four were already failing admission before P2). Of the 16
left in P2 form, 16 are admitted; 1 was pruned further by the P′ watcher when blind programs for its
final text arrived. Own judge on the P2 form: 2 accepted, 13 rejected (the rest not re-judged before the
freeze). Reading the new rejections: each finding names one example case, and with that case gone the next verdict
names another uncovered case of the same kind (`binary-log-reset`: 14 uncovered cases left, 1 cited; `eclipse-calendar`:
14 left, 1 cited; `ffi-layout`: 5 left, 1 cited) or a contradiction inside the text itself. Verdict: **did not help** —
a single pass keyed on case names removes too little; it would have to be iterated, and the limit of that iteration is
method P, which removes the hardness. It does no harm to hardness by construction.

**Plan instances stored as data (`plan_mat.py`), T+103 min.** 108 plan candidates converted (generator with its
working-out comments and stale `opt` fields replaced by `tests/instances.json`); 2 failed admission in the
converted form and were put back. For the candidates judged both before and after (snapshot at T+112 min: 18), the
verdict went from rejected to accepted for 5, stayed accepted for 11, stayed rejected for 1 and went from accepted to
rejected for 1. Verdict: helped on the one finding class it targets ("the generator says the optimum is X, the target
is Y").

**Second wave of plan briefs (`expand_plan.py`), T+80–130 min.** 141 briefs, 141 drafts,
77 candidates after repairs (the first wave gave 31 candidates from 58 briefs); 108 of
108 plan candidates are admitted at their final files. Own judge at the final text: 63 accepted,
31 rejected. Blind one-shot programs: on 72 of the admitted plan tasks some program reaches
every target, on 29 none does, 7 had no blind program at the final files. 27B agent
(run r05): tasks with a blind pass — 17 of 17 finished attempts resolved; tasks where every blind program misses a target —
2 of 2 finished attempts resolved; tasks without blind programs — 3 of 3 finished attempts resolved. So the plan method is specified but, on every finished
attempt I have, solved by the 27B; nothing in the data shows a plan task the 27B fails. In the final ranking the plan
tasks with a blind pass are therefore placed below the CLI tasks that a blind program passes, which puts them outside
the cap. The other plan tasks keep a low class value (0.2–0.3) and stay in: only the few finished attempts just
listed concern them.

**Agent runs r04 (hard-and-covered and pruned-none-pass classes), r05 (plan B2) and r06 (mined tasks).** Results by
class are in table 3.4. Finished attempts: r04 24 of 50 started, r05 22 of 52, r06
8 of 18. The three runs shared the Qwen server (about 120 attempts at once) and were cut by their
wall-clock limits; unfinished attempts are not counted either way. To see what the cut removed I counted the model
turns in the saved trajectories: finished attempts took 13 to 34 (median 22) turns in r04, 11 to 46 (median 22) in r05 and
14 to 24 (median 16) in r06; the attempts that were cut had reached at most 37, 35 and
23 turns (median 13, 11, 10; 9, 14 and
2 of them were still at turn 3 or earlier), and none was near the 100-turn limit. So the cut attempts
were cut for lack of model time, not after a long struggle. Attempts that need many turns are still more likely to be
cut than short ones, so the finished sample leans towards short attempts, and it is small: per-task conclusions from
one or two attempts are weak.

**What r04 says about the classes the pipeline was built to produce.** On tasks where every graded case is reproduced
by some blind program and no blind program passes them all, the 27B resolved 8 of 16 finished attempts
(hard-and-covered; 3 of 8 tasks never solved) and 3 of 8 (pruned, none pass;
4 of 6 tasks never solved). On raw first texts of the same two classes (r01/r02) the
counts were 0 of 2 and 0 of 3, a much smaller sample. 18 of the 25 tasks in r04
have a rewritten instruction; the 27B resolved 7 of 13 finished attempts on those and 4 of 11 on the tasks
whose instruction was never rewritten. So an agent with a shell and up to 100 turns solves a good part of what five
one-shot programs miss even without any rewrite, and "no blind program passes" is a much weaker guarantee of hardness
than the raw-text numbers suggested. A per-attempt rate near one half still leaves a task counting about two times in
three (P(at most 2 of 4) = 0.69 at 0.5), so these classes, with kept-hard, stay the most valuable part of the
delivery.


## 4. What was delivered and why

_Generated at T+154 min by `sec4_tables.py` from the delivered folders._

Delivered folders: 400; in the final ranking: 400; admitted at the delivered files: 400.

| class | delivered | A1 | A2 | A3 | perf | plan | own judge at delivered text: accepted / rejected / not judged | instruction rewritten | sum of ranking scores |
|---|---|---|---|---|---|---|---|---|---|
| plan with explicit target (B2) | 36 | 0 | 0 | 0 | 0 | 36 | 18 / 10 / 8 | 11 | 6.1 |
| covered, no blind program passes all ("hard-and-covered") | 29 | 10 | 12 | 5 | 2 | 0 | 17 / 10 / 2 | 19 | 9.6 |
| pruned (uncovered cases removed), none pass | 31 | 13 | 11 | 7 | 0 | 0 | 9 / 20 / 2 | 17 | 9.8 |
| kept-hard (uncovered cases kept) | 80 | 47 | 22 | 11 | 0 | 0 | 34 / 32 / 14 | 56 | 29.3 |
| gap (worked example or most cases uncovered) | 46 | 21 | 18 | 7 | 0 | 0 | 20 / 25 / 1 | 31 | 14.1 |
| no blind coverage measured | 21 | 10 | 6 | 5 | 0 | 0 | 0 / 1 / 20 | 2 | 4.3 |
| covered, some blind program passes all | 157 | 59 | 64 | 24 | 10 | 0 | 61 / 61 / 35 | 35 | 15.8 |
| total | 400 | 160 | 133 | 59 | 12 | 36 | 159 / 159 / 82 | 171 | 89.0 |

Delivered tasks with at least one finished 27B attempt (any version of the task): 46 — never solved 23, always solved 20, mixed 3.
Admitted candidates not delivered: 75.

**Why this set.** A folder that does not count costs nothing, so every admitted candidate is delivered up to the cap of
400, and the cap is applied to a ranking by estimated P(27B solves at most 2 of 4) x P(judge accepts) (`final.py`).
The per-class values come from the measurements in section 3 and, for the judge, from recipe 1's real rates moved by
my own judge's verdict; where a task has its own finished 27B attempts they replace the class value. The pool
(475 admitted candidates) is larger than the cap, so the ranking decides only which candidates are left out.
Left out are 75: the 72 plan tasks on which a blind one-shot program reaches every target (27B:
17 of 17 finished attempts resolved), the 2 lowest-ranked CLI tasks (`weighbridge-rollbook`, `xlsx-shared-formula`; the second was solved by the 27B in both finished attempts) and 1 near-duplicate
(`seam-bidi`, the lower-ranked member of a pair that Qwen judges to pose the same core problem). This final
delivery was made after the last agent run ended. It differs from the delivery made at T+133 min in one respect: the
plan class was moved down in the ranking because every finished 27B attempt on a plan task had resolved it (3.6), so
the blind-pass plan tasks gave their places to CLI tasks that a blind program passes (27B on raw texts:
19 of 22 finished attempts resolved, 2 of 13 tasks never solved).

**What the delivery consists of, in the order I expect it to count:**

* kept-hard and gap CLI tasks (the largest group): hard for the 27B by measurement on raw texts (0 of 12
  finished attempts resolved), but they carry cases that no blind program reproduced from the text. Their
  instructions went through up to two judge-driven rewrites and my judge accepts about half of them at the final
  text (kept-hard 34 of 66, gap 21 of 46). Two things are unmeasured here and decide most of the score: the real
  judge's rate on these texts, and how much hardness the rewrites cost (where it could be measured, a third of the
  rewritten tasks became blind-solvable);
* "hard-and-covered" and "pruned, none pass" CLI tasks: every graded case is reproduced by at least one independent
  program written from the text alone and no single program passes all of them. The 27B resolved 8 of 16 and
  3 of 8 finished attempts on them (r04), so roughly half of these tasks are expected to stay under the
  two-of-four limit;
* plan tasks (B2) on which no blind program reaches every target: the best-specified class by my judge; every
  finished 27B attempt on a plan task resolved it, so I expect few of them to count;
* the remainder: 157 CLI and perf tasks that a blind program passes in full and 21 tasks without a
  coverage record. The first group is specified, and most of it will be solved by the 27B. They are included only
  because folders are free.

**What was not delivered:** 11 CLI candidates that fail admission at their final files (the reference's output
differs from the stored expected result), and the 75 admitted candidates named above.

**Known weaknesses of the delivered set.** (i) Only a minority of the delivered tasks has finished 27B attempts, and
many of those were run on an earlier text of the task. (ii) The own judge had not returned a verdict on every final
text when modifications were frozen (table above, "not judged"), and it is stricter and noisier than the real judge
was on recipe 1; no calibration against real verdicts was done. (iii) Rewrites that state missing rules make
kept-hard tasks easier; the paired agent measurement of that (run r03) was abandoned for lack of Qwen capacity, and
the blind-program measurement (table 3.3c) covers 29 candidates. (iv) The "sum of ranking scores" in the table is the
output of the ranking model, built on small samples and on recipe 1's judge rates. It is not a measurement and I do
not claim it as an expected score. What I can state from measurements is narrower: of the 400 delivered tasks, all admitted by the harness
checks, 140 are in the three classes on which the 27B resolved 0 of 17 finished attempts on raw first
texts (kept-hard 80, pruned-none-pass 31, hard-and-covered 29; own judge at the delivered
text: 60 accepted and 62 rejected) and 46 are gap tasks (own judge: 20 accepted and 25 rejected); 36 are plan tasks, 157 are
CLI or perf tasks that a blind program passes in full, and 21 have no coverage record. How many count depends
on the real judge and on the 27B's rate on the final texts, and I measured neither on more than a small sample (r04:
8 of 16 and 3 of 8 finished attempts resolved on two of the hard classes after rewriting).


## 5. What I would try next

1. **Make the explicit-target plan tasks hard.** The method is the best-specified one here (my judge accepts 53% of
   its first texts against 14–29% for the CLI methods) but the 27B solved every finished attempt. Its difficulty is
   adjustable without touching the specification: targets can be tightened by giving the reference more search time
   or by taking the best of several independent planners, and instances can be mined the way method M mines cases
   (keep an instance when the plans of the blind programs miss the target and at least one independent program
   reaches it). 72 of the 108 plan tasks are passed by a blind one-shot program as generated; a target that only an
   exact or well-tuned search reaches is the direct fix, and the agent, not one-shot programs, has to be the screen.
2. **Run the 27B agent as the screen, not one-shot programs.** One-shot coverage was the affordable signal, but the
   agent solved a "gap" task 2/2 and the decisive number for the grade is the agent's rate. With the Qwen server kept
   below about 150 streams an attempt takes 20–35 minutes; the agent runs here started too late and too many at once
   (r02 finished 24 of 118 attempts). Two seeds on every candidate from minute 30 on, in a rolling queue, would give
   each delivered task a measured rate.
3. **Per-case evidence from the agent's own trajectories.** For kept-hard tasks, the cases the 27B's submitted
   programs fail could be compared with the cases the judge cites: cases failed by every solver *and* cited by the
   judge are gaps to state or remove; cases failed but never cited are the hardness to keep. P2 does the judge half of
   this only.
4. **Calibrate my judge against the real one.** My judge accepts 14% of one-call first texts where the real judge
   accepted about a third of recipe 1's hard tasks; I used it as a relative signal. If per-task verdicts of
   the real judge on earlier tasks can be recovered from `/app/context` (I did not check this), a small set of them
   should be used to fit the judge prompt and threshold in the first 20 minutes.
5. **Write the ticket from the test evidence, not from the code.** A2's ticket-last call still misstated rules. A third
   call that receives the ticket, the fixtures and the expected results and must derive every expected output by hand
   (and lists the ones it cannot derive) would turn the judge's most frequent finding into a generation-time repair.
6. **Spend less DeepSeek time on first-text judging of the easy class** and more on a second independent judge vote for
   the hard classes, where verdict noise decides the ranking.
7. **Check plan validators on JSON-shaped data at packaging time, and fix the case dump.** Two plan tasks failed
   admission after their instances were stored as JSON and were put back to generated instances; the packager should
   always score the round-tripped instance, so that the verifier and the agent's own use of the public validator
   agree. Likewise the CLI case dump must run with the same `PYTHONHASHSEED` as the capture of expected results
   (11 CLI candidates fail admission because the reference's output differs from the stored expected result; for the
   candidates touched by P2 the cause was this dump, for the others I did not establish it).


## Appendix: first-text findings and own-judge table by class (`jtab.py`, final state)

```
method/text-version: judged accepted
  A1 text v0 172 25
  A1 text v1 85 27
  A1 text v2 48 20
  A2 text v0 118 21
  A2 text v1 46 26
  A2 text v2 10 2
  A3 text v0 52 15
  A3 text v1 28 9
  A3 text v2 11 3
  perf text v0 11 5
  perf text v1 4 3
  plan text v0 136 71
  plan text v1 49 32
  plan text v2 15 11
class (latest verdict): judged accepted
  covered-nopass 22 15
  covered-pass 113 55
  gap 53 22
  kept-hard 82 35
  mined 22 9
  nocov 2 0
  plan 101 65
  pruned 30 9
first-text findings 1036 categories (a finding can match several):
  reference contradicts the text       630
  unstated default / edge behaviour    520
  ordering / tie-break                 181
  input shape never described          118
  rounding / numeric format            74
  error text / exit status             47
```
