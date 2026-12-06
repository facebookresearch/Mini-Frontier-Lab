cd /var/log/rsi/research && python3 - <<'EOF'
p = 'parts/5.md'; s = open(p).read()
a = s.index("5. **Calibrate `killed`.**"); b = s.index("6. **More target languages")
s = s[:a] + '''5. **Calibrate `killed` and select on it.** The effect-probe threshold (20) was set from one counter-example and the
   quantiles. Over all ended attempts of my samples (draft versions): tasks with killed < 33 — 7 solved of 17 ended
   attempts (killed 13: 2/2, 25: 2/2, 24: 1/2, 21: 1/2, 32: 1/2, four more tasks 0 solved); tasks with killed ≥ 33 —
   0 solved of 15 ended attempts (8 tasks). Small numbers, but they point the same way as the dead-code example: a
   threshold near 33 would have removed every task the 27B solved here. About half of the delivered tasks are below
   it (quartiles of `killed` in the table of section 4). With 4 seeds on ~40 tasks spread over killed = 15…60 the
   threshold could be fitted properly; then generate more candidates and deliver only those above it.
''' + s[b:]
a = s.index("7. **Trimmed tickets should be re-audited**")
s = s[:a] + '''7. **Audit until a pass comes back empty.** One audit pass has low recall: the second pass flagged ~60% of the
   trimmed texts and about a quarter of the clean ones again. This run did two passes with deletion after each; the
   twice-trimmed texts were not read a third time and the second pass did not return for part of the clean tier. Next:
   loop audit → delete until two consecutive passes are empty, and audit with two different prompts (sentence audit
   and whole-task check), since each found errors the other missed.
'''
open(p, 'w').write(s)
EOF
tail -n 5 /work/forge/logs/asm7.log | cut -c1-420; date -u +%H:%M:%S