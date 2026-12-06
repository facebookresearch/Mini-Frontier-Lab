cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 02:07 sample s0 finished; spec restart
- s0 `snmp-community-deferred` (sed, killed 42, draft ticket): resolved 0/4, 4 finished failures, all
  `unresolved:RepeatedFormatError@token_cap`, counts_by_27b_rule = true. Attempt durations 1913 s, 2007 s, 2014 s, 3216 s
  (the slowest one while 36-40 other attempts shared the two Qwen engines).
  Grader arithmetic: at ~0.6-0.9 h per token-cap attempt, 64 workers x 18 h / (4 x 0.75 h) ~ 380 such tasks can get a verdict.
- First spec tallies by family (63 audited): PS 13 clean, 2 flagged; sed 4 clean, 15 flagged (all 15 also called degenerate).
  The prose writer (method A: old draft + code, no thinking) is fine for PS policies (plain arithmetic layout code) and bad for
  sed policies (state machines whose code deviates from the brief).
- 02:07 killed both method-A instances. Now running: (P) method A on 205 PS candidates, 100 threads; (S) method B on 293 sed
  candidates, 110 threads: literal writer, thinking 1500, no old draft (only its title), told to describe what the code does
  "never what a sensible program of this kind would do" and to leave out state that cannot affect output; (R) repair pass on
  already flagged tickets, 40 threads, up to 3 audits per ticket.
- Effect probe on 751 candidates: 561 pass (235 PS, 326 sed).
EOF
cd /work/forge && grep -c "^SPEC " logs/specP1.log; grep -c "^SPEC " logs/specS1.log; grep -c "^REPAIR " logs/repair1.log; echo "ps: ok=$(grep -c '^PS ' logs/ps1.log) seen=$(awk '{print $2}' logs/ps1.log | sort -u | wc -l)"; date