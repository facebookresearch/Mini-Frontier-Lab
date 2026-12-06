cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 03:17–03:26

- **Delivery 4 published 03:21** (assembly 4; sed tickets with the last-line fix; 435 of 436 final folders admitted at
  the final hash; 118 folders needed a new admission run): 400 tasks = PS clean 224, sed clean 55, PS trimmed 54 (+4
  re-audited clean), sed trimmed 61 (+2 re-audited clean); 8 dropped as near-duplicates. The 400 cap binds for the
  first time: left out are the draft-based sed/A trimmed tickets, the re-audit-flagged ones and the tail of the
  2–3-sentence trimmed tier.
- **Delivery 5 published 03:22** (assembly 5; spec set frozen at 457 spec files after killing the last PS queue;
  `merge-multi-line-observation` excluded because the 27B solved it in both of my attempts): 400 tasks = PS clean 226,
  sed clean 55, PS trimmed 58 (+4), sed trimmed 55 (+2). `verify_final.py`: 400 folders, 400 with an admitted ledger
  record at the delivered hash, 0 problems (size, contract, last-line claim, sed assertion); `check_submission.py`:
  400 format_ok.
- **Second audit of trimmed tickets** (reaudit.py, first 12 results): 7 clean, 5 flagged again. So about 40% of
  "trimmed" tickets still contain a statement the auditor calls false — the trimmed tier is clearly weaker than I
  assumed when I designed it. Consequence: started `reaudit2.py` (03:24) on all 146 trimmed final instructions; the
  builder now deletes the 1–2 sentences a second audit flags (`trim2/` marker) and the assembly moves those tasks to the
  re-audited tier; tickets with 3+ new flags stay in the last tier.
- 27B at 03:24: s2 (PostScript drafts) now 12 ended attempts: 2 solved (`ps-alternating-row-pattern`,
  `ps-week-row-wrapping`, one each), 9 finished failures, 1 unfinished. So PostScript tasks are not uniformly out of
  reach either; no PS task solved twice so far. s3 (final-form tasks): still no ended attempt after 51 minutes.
EOF
cd /work/forge; grep -c REAUD logs/reaud3.log; grep REAUDERR logs/reaud3.log | head -3; date -u +%H:%M:%S