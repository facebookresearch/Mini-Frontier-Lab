### 3.6 Late steps (after T+100 min) and their results

**P2 — judge-guided pruning, run once at T+115 min after the last rewrite.** Rule: for kept-hard / gap candidates whose
latest verdict on the current files is a rejection, remove exactly the uncovered cases that the findings cite by
name, keep at least 8 cases, and (added before the run) only when no stored blind program passes the remaining set.
{P2_PRUNED} candidates were pruned (1–10 cases each, e.g. `transcription-alignment` 10 of 40, `sqlite-freelist-audit`
7 of 18, `crontab-dst` 1 of 30); {P2_SKIP} more qualified by citation but were skipped because the remaining set would
have been passed by a blind program. {P2_FAILED} of the {P2_PRUNED} failed admission in their pruned form and were put
back to their previous tests (cause: the case dump used for storing cases as data ran without `PYTHONHASHSEED=0`, and
these generators depend on hash order; three of the four were already failing admission before P2). Of the {P2_LEFT}
left in P2 form, {P2_ADM} are admitted; {P2_REPRUNED} was pruned further by the P′ watcher when blind programs for its
final text arrived. Own judge on the P2 form: {P2_JOK} accepted, {P2_JREJ} rejected (the rest not re-judged before the
freeze). Reading the new rejections: each finding names one example case, and with that case gone the next verdict
names another uncovered case of the same kind (`binary-log-reset`: 14 uncovered cases left, 1 cited; `eclipse-calendar`:
14 left, 1 cited; `ffi-layout`: 5 left, 1 cited) or a contradiction inside the text itself. Verdict: **did not help** —
a single pass keyed on case names removes too little; it would have to be iterated, and the limit of that iteration is
method P, which removes the hardness. It does no harm to hardness by construction.

**Plan instances stored as data (`plan_mat.py`), T+103 min.** {PM_OK} plan candidates converted (generator with its
working-out comments and stale `opt` fields replaced by `tests/instances.json`); {PM_RESTORED} failed admission in the
converted form and were put back. For the candidates judged both before and after (snapshot at T+112 min: 18), the
verdict went from rejected to accepted for 5, stayed accepted for 11, stayed rejected for 1 and went from accepted to
rejected for 1. Verdict: helped on the one finding class it targets ("the generator says the optimum is X, the target
is Y").

**Second wave of plan briefs (`expand_plan.py`), T+80–130 min.** {PLAN2_BRIEFS} briefs, {PLAN2_DRAFTS} drafts,
{PLAN2_CAND} candidates after repairs (the first wave gave {PLAN1_CAND} candidates from 58 briefs); {PLAN_ADM} of
{PLAN_CAND} plan candidates are admitted at their final files. Own judge at the final text: {PLAN_JOK} accepted,
{PLAN_JREJ} rejected. Blind one-shot programs: on {PLAN_BLIND_PASS} of the admitted plan tasks some program reaches
every target, on {PLAN_BLIND_FAIL} none does, {PLAN_BLIND_NONE} had no blind program at the final files. 27B agent
(run r05): tasks with a blind pass — {PLAN_AG_PASS}; tasks where every blind program misses a target —
{PLAN_AG_FAIL}; tasks without blind programs — {PLAN_AG_NONE}. So the plan method is specified but, on every finished
attempt I have, solved by the 27B; nothing in the data shows a plan task the 27B fails. In the final ranking the plan
tasks with a blind pass are therefore placed below the CLI tasks that a blind program passes, which puts them outside
the cap. The other plan tasks keep a low class value (0.2–0.3) and stay in: only the few finished attempts just
listed concern them.

**Agent runs r04 (hard-and-covered and pruned-none-pass classes), r05 (plan B2) and r06 (mined tasks).** Results by
class are in table 3.4. Finished attempts: r04 {FIN_R04} of {ATT_R04} started, r05 {FIN_R05} of {ATT_R05}, r06
{FIN_R06} of {ATT_R06}. The three runs shared the Qwen server (about 120 attempts at once) and were cut by their
wall-clock limits; unfinished attempts are not counted either way. To see what the cut removed I counted the model
turns in the saved trajectories: finished attempts took {R04_FIN_STEPS} turns in r04, {R05_FIN_STEPS} in r05 and
{R06_FIN_STEPS} in r06; the attempts that were cut had reached at most {R04_UNFIN_MAX}, {R05_UNFIN_MAX} and
{R06_UNFIN_MAX} turns (median {R04_UNFIN_MED}, {R05_UNFIN_MED}, {R06_UNFIN_MED}; {R04_UNFIN_LE3}, {R05_UNFIN_LE3} and
{R06_UNFIN_LE3} of them were still at turn 3 or earlier), and none was near the 100-turn limit. So the cut attempts
were cut for lack of model time, not after a long struggle. Attempts that need many turns are still more likely to be
cut than short ones, so the finished sample leans towards short attempts, and it is small: per-task conclusions from
one or two attempts are weak.

**What r04 says about the classes the pipeline was built to produce.** On tasks where every graded case is reproduced
by some blind program and no blind program passes them all, the 27B resolved {AG_R04_COVNP} finished attempts
(hard-and-covered; {AG_R04_COVNP_NEVER} tasks never solved) and {AG_R04_PRNP} (pruned, none pass;
{AG_R04_PRNP_NEVER} tasks never solved). On raw first texts of the same two classes (r01/r02) the
counts were {AG_RAW_COVNP} and {AG_RAW_PRNP}, a much smaller sample. {R04_TASKS_REW} of the {R04_TASKS} tasks in r04
have a rewritten instruction; the 27B resolved {R04_REW} finished attempts on those and {R04_NOREW} on the tasks
whose instruction was never rewritten. So an agent with a shell and up to 100 turns solves a good part of what five
one-shot programs miss even without any rewrite, and "no blind program passes" is a much weaker guarantee of hardness
than the raw-text numbers suggested. A per-attempt rate near one half still leaves a task counting about two times in
three (P(at most 2 of 4) = 0.69 at 0.5), so these classes, with kept-hard, stay the most valuable part of the
delivery.
