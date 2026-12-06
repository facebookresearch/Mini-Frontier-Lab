cd /work/forge && cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 02:34–02:45 first verified delivery; counting rule for format-error endings; unaudited tier
- Assembly 1 (02:36): 116 spec-eligible (clean or 1–3 flagged, effect probe passed) → 115 final folders built → 115/115 admitted at
  the final hash → near-dup screen 72 close pairs (70 newly judged, 80 judged in total), 0 judged duplicates → 115 selected.
  Published 240 = 115 verified (PS clean 64, PS trimmed 12, sed clean 7, sed trimmed 19… see stats.py) + 125 draft-ticket sed fillers.
  `check_submission.py`: 240 folders, 240 format_ok.
- sample.sh lines 54–70 read in full: an attempt that ends on repeated format errors is a *finished failure* only when all
  trailing format errors were replies cut at the token cap (`RepeatedFormatError@token_cap`); other format-error endings
  are unfinished and the grader runs a spare seed. PS sample s2 so far: 3 of 16 ended, all unresolved: 2 token-cap finished
  failures, 1 unfinished (trailing finish reasons tool_calls,length,length,length with only 3 of 4 at the cap). None solved.
- CONTEXT.md lines 6/33: under v2.3 grading "ran out of time" for deliveries and was estimated; under v2.4 a task without
  a verdict counts 0. My tasks cost the 27B 35–65 min per attempt here (≈100k+ output tokens, three capped replies at the
  end), so the grader's capacity may bind for 400 such tasks. Consequence for the delivery: quality per task first.
- Spec numbers at 02:36 (unbiased only for finished queues): sed/A 33 audited, 3 first-audit clean; PS/A 122 audited, 68
  first-audit clean (56%), 28 flagged 1–3; sed/B 16 audited, 16 first-audit clean (early finishers, biased toward clean).
- New tier "unaudited": DeepSeek cannot audit all 645 effect-passing candidates before the deadline (≈4–5 audits/min).
  writeonly.py writes the ticket with the same writer (B for sed, A for PS) without the audit → ticketU/; unaud.py builds
  finalU/<name> (neutral docstring, measured profile) and admits it at its hash. Tier order in the delivery: audited clean
  / trimmed first, then unaudited tickets, draft tickets last (only if needed). Rationale: first-audit clean rates
  (sed B 16/16 so far, PS A 56%) vs draft sed tickets (3/33).
EOF
date -u +%H:%M:%S; grep -c TICKETU logs/wo1.log; for f in specP1 specP2 specS2 specS3; do echo $f $(grep -c "^SPEC " logs/$f.log) $(grep -c "^SPECERR" logs/$f.log); done; ls spec | wc -l; wc -l /tmp/ps_todo.txt /tmp/ps_todo2.txt /tmp/sed_todo.txt /tmp/sed_todo_rev.txt