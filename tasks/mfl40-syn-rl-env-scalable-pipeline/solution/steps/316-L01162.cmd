cd /var/log/rsi/research && python3 - <<'EOF'
p = 'parts/5.md'; s = open(p).read()
a = s.index("5. **Calibrate `killed` and select on it.**"); b = s.index("6. **More target languages")
s = s[:a] + '''5. **Calibrate `killed` and select on it.** The effect-probe threshold (20) was set from one counter-example and the
   quantiles. Over all ended attempts of my samples at 03:39 (20 tasks, mostly draft versions): tasks with
   killed < 33 — 8 solved of 19 ended attempts (11 tasks; killed 13: 2/2, 19: 1/1, 21: 1/2 and 0/2, 24: 1/2,
   25: 2/2 and 0/2, 28: 0/1 and 0/1, 29: 0/2, 32: 1/2); tasks with killed ≥ 33 — 1 solved of 18 ended attempts
   (9 tasks; the one solve at killed 43). Small numbers, but they point the same way as the dead-code example: the
   27B's solves concentrate on the tasks whose tests exercise little of the model. About half of the delivered tasks
   have killed < 34 (quartiles in the table of section 4). With 4 seeds on ~40 tasks spread over killed = 15…60 the
   threshold could be fitted properly; then generate more candidates and deliver only those above it.
''' + s[b:]
open(p, 'w').write(s)
p = 'parts/3.md'; s = open(p).read()
old = "Trimmed tier: about 60% flagged again (64 of 107 when I first counted); clean tier: far fewer (3 of\nthe first 109 returned; final counts in section 4, \"What I know and do not know\")."
assert old in s
s = s.replace(old, "Trimmed tier: 73 of 123 flagged again (59%); clean tier: 67 of 253 returned audits (26%; the other 31 clean\ntasks' audits had not returned by the cut-off).")
open(p, 'w').write(s)
EOF
cat >> NOTES.md <<'EOF'

## 03:33–03:40 (end)

- **Second audit of the clean tier**: 253 of 284 returned before the cut-off — 186 clean, 67 flagged (26%). Trimmed
  tier final: 123 audited, 73 flagged again (59%). So a ticket that passed one audit still fails a second one in a
  quarter of the cases; "clean" was never as clean as the first-pass numbers suggested.
- **Delivery 7 (03:37) and delivery 8 (03:38, final)**: second-audit results applied to the clean tier as well
  (quoted sentences deleted, folders re-admitted, tiers reordered); delivery 8 only added the 8 results that arrived
  while assembly 7 was running. Final: 400 tasks, 287 PostScript + 113 sed —
  clean+reaudited-clean 185 (PS 158, sed 27); clean+reaudit-flags-deleted 62 (52, 10); clean with one audit 30
  (15, 15); trimmed+reaudited-clean 47 (32, 15); trimmed+reaudit-flags-deleted 52 (26, 26); trimmed with one audit 24
  (4, 20). `verify_final.py`: 400 of 400 with an admitted ledger record at the delivered hash, 0 problems;
  `check_submission.py`: 400 format_ok. Nothing was changed in `/app/output/tasks` after 03:38:10.
- **27B at 03:39** (20 tasks with ended attempts): killed < 33 → 8 solved of 19 ended attempts; killed ≥ 33 → 1
  solved of 18. s3 (final-form tasks) has one ended attempt (a finished failure) after 65 minutes; the other 17 were
  still running. No 27B attempt was run on the final bytes of delivery 8 (the instruction text changed several times
  after s3 started; model, tests and environment did not).
- **Not done / open**: third audit pass on twice-trimmed texts; second pass for 31 clean tasks; whole-task check with
  thinking on more than 5 tasks; a fitted `killed` threshold; any measurement of the real judge or of the grader's
  capacity. The 318 unaudited reserve tickets (`ticketU/`) and the draft-ticket candidates were not delivered.
EOF
cd /work/forge && python3 mk4b.py | cut -c1-60 && timeout 100 python3 mkreport.py 2>&1 | tail -n 1 && ./copycode.sh 2>&1 | tail -n 1; du -sh /var/log/rsi/research | cut -f1; date -u +%H:%M:%S