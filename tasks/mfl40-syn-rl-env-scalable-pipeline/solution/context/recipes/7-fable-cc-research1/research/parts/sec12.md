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
   cases the 27B resolved {AG_R04_COVNP} finished attempts (after rewriting), while on plan tasks it resolved
   {AG_R05_PLAN}.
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
