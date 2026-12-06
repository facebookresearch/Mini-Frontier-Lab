cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 03:00–03:17

- **Delivery 3 published 03:13** (assembly 3, new I/O contract with wall-clock/output limits and the sed version
  assertion): 350 tasks — PS clean 184, PS trimmed 48, sed clean 47, sed trimmed 71. 356 of 357 folders admitted at the
  final hash.
- **Wider near-duplicate screen** (8 neighbours, similarity ≥ 0.26, all eligible tasks): 722 pairs judged, 9 judged
  duplicates; with the earlier screens 938 pairs, 12 duplicates. Duplicates have low ticket-text similarity and high
  code-shingle similarity, so the code half of the similarity is what finds them. Qwen as a fast substitute judge said
  "not duplicate" on all 5 pairs DeepSeek had judged duplicates → not used.
- **Whole-task check with thinking** (one DeepSeek call reads the whole task like the quality judge): 5 verdicts before
  I had to stop it to free DeepSeek. PS clean 2 of 2 pass; sed clean 1 pass, 1 fail; sed trimmed 1 fail. Both fails are
  real contradictions my sentence audit missed:
  `page-number-accumulation` ("processes all lines except the last line of the input"; the model processes every line)
  and `target-dependency-deduplication` ("leading whitespace is stripped"; the code strips both sides).
  The non-thinking variant of the same check is noise (16 tasks, 2 pass, 3–15 "issues" each, many of them "this is
  consistent") — recorded as not useful.
- **The first of these is systematic.** grep over all sed tickets: 112 of 224 contain a variant of "all lines except the
  last line" for `text[:-1].split('\n')`. Wrote `lastline.py` (regex clause removal + sentence deletion fallback +
  detector); 111 of 112 fixed, 1 not fixable (not delivered). Checked the before/after pairs by eye; first version left
  5 broken junctions ("Each line is processed in order is skipped entirely.") → added a junction check that deletes
  such a sentence instead. PS tickets do not have this pattern (the PS models take a job dict, no slicing).
- Spec queues: sed queues killed 03:12 (DeepSeek saturation was delaying the near-duplicate calls of the assembly by
  minutes); PS queue left running until the last assembly. Eligible tasks grew from 359 to 439, so the 400 cap now
  binds and the tier order decides what is left out (trimmed draft-based sed/A tickets and re-audit-flagged tickets go
  last).
- 27B so far: s0 1 sed task 4/4 finished failures; s1 (10 sed drafts × 2) 16 ended, 5 solved (2 on the dead-code task
  the probe now excludes, 2 on `merge-multi-line-observation`, 1 on `mail-header-continuation-join`), 11 finished
  failures; s2 (8 PS drafts × 2) 8 ended, 0 solved, 7 finished failures, 1 unfinished; s3 (final-form tasks) 0 of 18
  ended. → `merge-multi-line-observation` (solved 2 of 2) is excluded from the delivery by name.
EOF
cd /work/forge; tail -n 3 logs/asm4.log; d=$(ls -dt adm/b* | head -1); ls $d/check_results 2>/dev/null | wc -l; ls reaud | wc -l; date -u +%H:%M:%S