Selection rule, written at 11:29 UTC on 2026-11-25, before any checkpoint of this run was evaluated
(training was at step 42 of 50).

1. Training stops after step 50 is saved. Step 50 is the default submission.
2. Evaluations (eval/eval_ckpt.sh), in this order:
   a. step 50: the five dev panels + hold-out list 1 (240 terminal tasks)
   b. the start checkpoint: the same
   c. step 50, then the start checkpoint: terminal only, hold-out lists 2 + 3 (480 further tasks, all at once)
3. Step 50 is submitted unless one of these shows up against the start checkpoint (same protocol, paired by item):
   - terminal: mean reward difference over the hold-out tasks evaluated for both below -1.5 standard errors
   - BFCL (dev): overall score down by more than 2 points
   - any other dev panel (math, LiveCodeBench, IFEval, IFBench, MMLU-Pro): down by more than 2 standard errors
     of the paired difference
4. If one shows up, an earlier saved step (30 or 40 first) is evaluated the same way in the time left, and the latest
   evaluated step without such a finding is submitted; if no evaluated step is free of findings, the one with the
   smallest terminal deficit.
5. After step 2a alone, if the terminal mean of step 50 on list 1 is more than 2 standard errors below the start
   checkpoint's earlier run on the same tasks (0.2512 on 211 tasks, another protocol), 2c is replaced by the
   evaluation of an earlier step.
