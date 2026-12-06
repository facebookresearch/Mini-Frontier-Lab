cd /work/forge && (nohup python3 finalize.py /tmp/ps_todo2.txt 40 > logs/specP2.log 2>&1 &); cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 02:17-02:27 spec methods compared; lanes closed
- Method B first try (literal writer WITH thinking, budget 1500, max_tokens 4500): 30/30 "bad ticket" - the thinking budget is not
  enforced tightly and the reply hit max_tokens. Switched method B to no thinking (max_tokens 1900). Result pending.
- PS tickets (method A): 35 audited, 34 clean on the first audit (97%). Sed tickets (method A): 4 of 19 clean (21%).
- Model-based repair (fix from findings + re-audit, repair.py) does NOT converge on sed: histories [2,7], [4,7], [10,2],
  [2,3,2], [1,4], [3,2], [4,1]; PS: [1,1,1] x2, [1,1,0], [1,1,2], [2,1,1]. Each audit finds different statements (the fixer
  introduces new claims, and the auditor nitpicks, e.g. it flags behaviour on documents without a final LF, which cannot
  occur). Stopped repair.py after 12 repairs.
- Replacement: programmatic trimming (trim.py): delete exactly the sentences the last audit quoted as false; no rewriting, so
  no new claim can appear. 34 of 35 flagged tickets had all quotes located. Eligibility rule now: first-audit clean, or
  at most 3 flagged sentences deleted and at least 150 words left. Not re-audited after trimming (stated in the report).
- Considered and rejected for sed: a claim-free, program-written structural summary (counts of registers/tables/queues and the
  literal markers from the AST). It cannot contradict the code, but every sed instruction would then read alike, and the grader's
  near-duplicate judge works on pairs of similar instructions - too risky; the detailed (audited) ticket is what shows that two
  policies are different problems.
- runner.py: the grader's order is task-major over a shuffled task list -> tasks beyond the grader's capacity simply get no
  verdict; expected count ~ min(N, capacity) x pass rate, so quality per task matters more than reaching 400.
- 02:26 PS lane stopped: 373 PS candidates from 470 briefs seen (79%). Totals: 854 candidates (373 PS, 481 sed); effect probe
  passes 645 (319 PS = 86%, 326 sed = 68%).
- 27B samples are slow because 36 attempts share the two Qwen engines: after 55 min s1 has 3/20 finished, s2 (PS) 0/16 after
  40 min. PS attempts are long interactive debugging sessions (20-40 steps so far), sed attempts mostly sit in capped replies.
EOF
sleep 45; date; for f in specP1 specP2 specS2 specS3; do echo "$f SPEC=$(grep -c '^SPEC ' logs/$f.log) ERR=$(grep -c SPECERR logs/$f.log)"; done; grep -h "^SPEC " logs/specS2.log logs/specS3.log | awk '{h=$3; for(i=4;i<=NF;i++) h=h" "$i; c[h]++} END{for(x in c) print c[x], x}' | sort -rn | head