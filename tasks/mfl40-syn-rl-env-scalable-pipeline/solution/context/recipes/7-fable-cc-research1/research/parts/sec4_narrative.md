**Why this set.** A folder that does not count costs nothing, so every admitted candidate is delivered up to the cap of
400, and the cap is applied to a ranking by estimated P(27B solves at most 2 of 4) x P(judge accepts) (`final.py`).
The per-class values come from the measurements in section 3 and, for the judge, from recipe 1's real rates moved by
my own judge's verdict; where a task has its own finished 27B attempts they replace the class value. The pool
({POOL_ADM} admitted candidates) is larger than the cap, so the ranking decides only which candidates are left out.
Left out are {OUT_N}: the {OUT_PLAN_BLINDPASS} plan tasks on which a blind one-shot program reaches every target (27B:
{PLAN_AG_PASS}), the {OUT_CLI} lowest-ranked CLI tasks ({OUT_CLI_NAMES}; the second was solved by the 27B in both finished attempts) and {OUT_DUP} near-duplicate
({OUT_DUP_NAMES}, the lower-ranked member of a pair that Qwen judges to pose the same core problem). This final
delivery was made after the last agent run ended. It differs from the delivery made at T+133 min in one respect: the
plan class was moved down in the ranking because every finished 27B attempt on a plan task had resolved it (3.6), so
the blind-pass plan tasks gave their places to CLI tasks that a blind program passes (27B on raw texts:
{AG_RAW_COVPASS} finished attempts resolved, {AG_RAW_COVPASS_NEVER} tasks never solved).

**What the delivery consists of, in the order I expect it to count:**

* kept-hard and gap CLI tasks (the largest group): hard for the 27B by measurement on raw texts ({AG_RAW_KEPT}
  finished attempts resolved), but they carry cases that no blind program reproduced from the text. Their
  instructions went through up to two judge-driven rewrites and my judge accepts about half of them at the final
  text (kept-hard 34 of 66, gap 21 of 46). Two things are unmeasured here and decide most of the score: the real
  judge's rate on these texts, and how much hardness the rewrites cost (where it could be measured, a third of the
  rewritten tasks became blind-solvable);
* "hard-and-covered" and "pruned, none pass" CLI tasks: every graded case is reproduced by at least one independent
  program written from the text alone and no single program passes all of them. The 27B resolved {AG_R04_COVNP} and
  {AG_R04_PRNP} finished attempts on them (r04), so roughly half of these tasks are expected to stay under the
  two-of-four limit;
* plan tasks (B2) on which no blind program reaches every target: the best-specified class by my judge; every
  finished 27B attempt on a plan task resolved it, so I expect few of them to count;
* the remainder: {DEL_EASY} CLI and perf tasks that a blind program passes in full and {DEL_NOCOV} tasks without a
  coverage record. The first group is specified, and most of it will be solved by the 27B. They are included only
  because folders are free.

**What was not delivered:** {NOT_ADM} CLI candidates that fail admission at their final files (the reference's output
differs from the stored expected result), and the {OUT_N} admitted candidates named above.

**Known weaknesses of the delivered set.** (i) Only a minority of the delivered tasks has finished 27B attempts, and
many of those were run on an earlier text of the task. (ii) The own judge had not returned a verdict on every final
text when modifications were frozen (table above, "not judged"), and it is stricter and noisier than the real judge
was on recipe 1; no calibration against real verdicts was done. (iii) Rewrites that state missing rules make
kept-hard tasks easier; the paired agent measurement of that (run r03) was abandoned for lack of Qwen capacity, and
the blind-program measurement (table 3.3c) covers 29 candidates. (iv) The "sum of ranking scores" in the table is the
output of the ranking model, built on small samples and on recipe 1's judge rates. It is not a measurement and I do
not claim it as an expected score. What I can state from measurements is narrower: of the {DEL_N} delivered tasks, all admitted by the harness
checks, {DEL_HARD3} are in the three classes on which the 27B resolved {AG_RAW_HARD} finished attempts on raw first
texts (kept-hard {DEL_KEPT}, pruned-none-pass {DEL_PRNP}, hard-and-covered {DEL_COVNP}; own judge at the delivered
text: {DEL_HARD3_J}) and {DEL_GAP} are gap tasks (own judge: {DEL_GAP_J}); {DEL_PLAN} are plan tasks, {DEL_EASY} are
CLI or perf tasks that a blind program passes in full, and {DEL_NOCOV} have no coverage record. How many count depends
on the real judge and on the 27B's rate on the final texts, and I measured neither on more than a small sample (r04:
{AG_R04_COVNP} and {AG_R04_PRNP} finished attempts resolved on two of the hard classes after rewriting).
