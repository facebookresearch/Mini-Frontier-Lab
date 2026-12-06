cat > /var/log/rsi/research/parts/5.md <<'EOF'
## 5. What I would try next

1. **Measure the grader's judge, not my proxy.** My audit asks one narrow question (which ticket sentences does the
   normative code falsify?). The grader's judge reads the whole task. A whole-task check (`wholejudge.py`) was only run
   on a handful of tasks at the end and its non-thinking verdicts were noisy (it passed tasks while listing "issues" it
   then called stated). Next: run the whole-task check with thinking on every delivered task, cluster its findings, and
   fix the systematic ones in the I/O contract (this run fixed two that it surfaced: the wall-clock/output limits of the
   checker and the missing proof of the sed version; see section 4).
2. **Make the audit cheaper so that every delivered task is audited.** One audit costs 15–25 stream-minutes because
   the thinking budget is not enforced; 30% of the sed audits were lost when thinking ran past the token limit. Options:
   statement-wise audit (split the ticket into sentences and ask yes/no per sentence with a short budget, in parallel),
   or generate executable probes per sentence (the writer emits, for each claim, an input/expected-output pair which is
   then *run* against the model — a programmatic check with no auditor at all).
3. **Fix the policy instead of the prose.** Most sed contradictions come from the policy being a buggy implementation
   of its brief (a queue popped from the wrong end, a flag never set). A lane step that rejects such policies before
   packaging (effect probe + a check that every register/table that is written is also read) would raise the
   first-audit clean rate and the hardness at the same time.
4. **Budget the grader's time.** A token-cap ending costs the 27B ~100k output tokens (35–65 min per attempt on this
   machine with 40–60 attempts sharing two engines). 400 such tasks may not all get a verdict in 18 h. I would look
   for families whose failing attempts end early and cheaply (the agent submits a wrong answer within a few steps),
   measure time-to-ending per family first, and compose the delivery by expected verdicts per grading hour.
5. **Calibrate `killed`.** The effect-probe threshold (20) was set from one counter-example and the quantiles. With
   more 27B attempts per task (4 seeds on ~40 tasks spread over killed = 15…60) the threshold could be fitted; my
   samples only establish "killed 13 → solved 2/2" and "killed ≥ 21 → 1 solved among the finished attempts".
6. **More target languages for the same model→constrained-target idea** (awk without functions, `dc`, `jq` without
   `def`, GNU `m4`, POSIX `bc`): each needs a compiler from the policy DSL so that the reference solution is
   generated, not written by a model; this keeps admission at 100% and multiplies the number of distinct problems
   without near-duplicates inside one family.
7. **Trimmed tickets should be re-audited** (one more audit each); this run did not have the DeepSeek time.
EOF
cd /work/forge && date -u +%H:%M:%S; tail -3 logs/asm2.log | cut -c1-200; wc -l adm/ledger.jsonl; cat logs/wj1t.log | cut -c1-160