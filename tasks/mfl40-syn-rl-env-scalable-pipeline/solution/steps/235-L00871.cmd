cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 02:45–03:00 second verified delivery; whole-task check; I/O contract fix; unbiased audit rates
- Audit rates once the queues were mostly through (02:58; the early figures were biased toward clean because clean
  audits return sooner): PS/A 239 audited, 137 first-audit clean (57%), 187 clean after the in-line model fix (78%), 52
  flagged 1–3; sed/B 107 audited, 28 first-audit clean (26%), 44 clean after the fix (41%), 59 flagged 1–3, 4 flagged 4+;
  sed/A (final) 33 audited, 3 first-audit clean (9%). So the literal writer B is ~3x better than A on sed but far from
  the 16/16 the first finishers suggested. Audits lost to thinking past max_tokens ("no audit object"): 26 sed, 20 PS.
- writeonly.py: 318 unaudited tickets written (stopped at 02:59 to free DeepSeek for audits and near-dup calls).
- wholejudge.py (own whole-task check, one DeepSeek call reads every file):
  * without thinking it is noise: 16 tasks, 2 "pass", 3–15 "issues" per task, most of them of the form "X is stated …
    this is consistent"; it also flagged true statements of method-B tickets as "unstated".
  * recurring items that are real and systematic: (1) the checker's wall-clock `timeout=` (30 s sed, 26 s PS) and the
    3 MiB output cap are not in the instruction, which only gave the CPU limit (raised in 4 of 16 tasks); (2) "the
    environment does not guarantee GNU sed 4.9" (2 of 9 sed tasks).
  * first thinking verdict: pass, 0 issues (two-phase-commit-with-undo-log). 48 more thinking checks started 02:59.
- Fix applied 02:54 (all final folders rebuilt into final3/, all re-admitted at the new hash):
  sed contract now says "Each run of the script is limited to 10 CPU seconds, 30 seconds of wall-clock time and 3 MiB
  of output; the reference solution stays inside these limits on every hidden document"; PS contract says "Each job is
  limited to 13 CPU seconds and 26 seconds of wall-clock time, and neither loading the file nor calling the procedure
  may write anything to standard output or standard error"; the sed Dockerfile gets
  `RUN sed --version | head -n 1 | grep -qx 'sed (GNU sed) 4.9'` (checked on the base image: passes).
- Assembly 2 (published 02:59, earlier contract): 281 eligible → 279 final folders → 279/279 admitted at the final hash
  (383 s, 48 workers) → 216 close pairs (174 newly judged; DeepSeek saturated, the step took 6 min) → 5 pairs judged
  near-duplicates in total, 4 tasks dropped → 275 delivered: PS clean 159, PS trimmed 41, sed clean 36, sed trimmed 39;
  no draft-ticket task left in the delivery. check_submission: 275 format_ok.
  Near-duplicates found (same DSL skeleton, different vocabulary), e.g. alias-resolved-log-translation /
  printer-status-alias-expander, undo-redo-pending-queue / undo-redo-rename-chains, chip-read-buffer-until-marker /
  open-house-scope. Their ticket-text similarity is low (0.17–0.38) and code-shingle similarity high (0.59–0.70), so the
  code channel is what finds them → started a wider screen (8 neighbours, threshold 0.26) over all final folders.
- 27B so far: s1 (sed drafts) 13 ended: 3 solved (2 on the dead-code task, 1 on merge-multi-line-observation), 10 finished
  failures; s2 (PS drafts) 4 ended: 0 solved, 3 finished failures, 1 unfinished; s3 (final-form) 0 of 18 ended after 25 min.
EOF
cd /work/forge; date -u +%H:%M:%S; tail -1 logs/asm3.log | cut -c1-200; b=$(ls -t adm | grep '^b' | head -1); cut -c1-200 adm/$b/check_results/summary.json 2>/dev/null | tr '\n' ' '; echo; cat logs/ndwide1.log | tail -2