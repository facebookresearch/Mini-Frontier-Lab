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
reaches every target on 72 of the 108; the 27B resolved {AG_R05_PLAN} finished attempts in run r05 (tasks with a
finished attempt that were never solved: {AG_R05_PLAN_NEVER}), including the finished attempts on tasks where every
blind program misses a target ({PLAN_AG_FAIL}). Verdict: **reached "specified", did not reach "hard"**. With a public
validator and a published target the agent can test its own plan and iterate until it passes, which is exactly what
makes the task fair and also what makes it solvable; and the target is only as demanding as the reference DeepSeek
wrote, which is usually a greedy or small search that the 27B matches.

### 3.3 Checks of the instruction against tests, data and reference

**Per-case blind coverage (`blind.py`, `casecheck.py`).** Up to 3 DeepSeek (thinking) and 2 Qwen (non-thinking)
one-shot programs are written from the public files only and run against every graded case. A case that some
independent program reproduces is derivable from the text; a case nobody reproduces is either hard or unstated. This
is the measurement no earlier recipe had, and it predicts the 27B: on raw first texts (runs r01 and r02) the 27B
resolved {AG_RAW_COVPASS} finished attempts on tasks that some blind program passes in full, and {AG_RAW_HARD} on
kept-hard, pruned-none-pass and hard-and-covered tasks together. Verdict: helped; every later decision uses it.
Limits: one-shot programs under-estimate an agent with a shell (the "gap" task `xlsx-shared-formula` was solved 2 of
2; in run r04 the 27B resolved {AG_R04_COVNP} finished attempts on hard-and-covered tasks), and Qwen with thinking was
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
the 27B ({AG_RAW_COVPASS} above). 50 candidates were restored to their full case sets (`restore.py`). The direct
paired measurement (pruned versus full versions of the same tasks, run r03) was started and then stopped for lack of
Qwen capacity before any attempt finished, so this verdict rests on the blind-pass predictor. Verdict: hurt; withdrawn.

**P′ — prune only when the task stays hard.** Uncovered cases are removed only if no blind program passes the
remaining set; otherwise every case is kept ("kept-hard") and the rewrite loop has to state the missing rules. This is
the policy the delivered tasks went through. On the classes it produces, the 27B resolved {AG_RAW_PRNP} finished
attempts on raw texts and, in run r04, {AG_R04_PRNP} on pruned-none-pass tasks (never solved: {AG_R04_PRNP_NEVER}
tasks) and {AG_R04_COVNP} on hard-and-covered tasks (never solved: {AG_R04_COVNP_NEVER} tasks). Verdict: keeps part of
the hardness: more than P by the blind-pass predictor, less than leaving the uncovered cases in by the agent numbers
(kept-hard {AG_RAW_KEPT} on raw texts).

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
valid new case and 4 runs failed (table 3.5). 27B on mined tasks (run r06): {AG_R06_NOPASS} finished attempts resolved
where no blind program passes any more, {AG_R06_PASS} where some still do. Verdict: works as designed but converts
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
