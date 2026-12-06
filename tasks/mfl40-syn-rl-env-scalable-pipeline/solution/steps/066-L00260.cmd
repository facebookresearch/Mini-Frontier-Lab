cd /work/forge && cat >> /var/log/rsi/research/NOTES.md <<'EOF'
- 01:12 sed lane wave 1 running at 140 threads; error classes after ~170 failures: bad register (dynamic names) 37,
  unknown expr (len/arith) 28, too trivial 23, newline literal 19, non-literal delimiter 14, syntax 20 -> appended a
  "common mistakes" block to the prompt for wave 2 (briefs2: 864 briefs, 184 areas x 6).
- 01:20 admission of the first 206 sed candidates: 206/206 admitted (check_tasks.sh, 48 workers, ~2.5 min).
- 01:23 harness facts: runner gives each reply min(31,908, room) tokens; mini-swe-agent ends an attempt after 3
  consecutive format errors; a reply cut at the cap before a tool call is a format error -> "RepeatedFormatError@token_cap"
  = finished failure. Runner schedule comment: the grader shuffles tasks and (task-major) runs each task's seeds back to
  back -> slow attempts cost grading wall time; a task not reached in 18 h counts 0. So attempt wall time matters.
- 01:27 FIRST DELIVERY: 206 sed tasks (draft tickets) in /app/output/tasks; check_submission: 206 format_ok.
- 01:28 sample s0 (1 sed task x 4 seeds, started 01:09): every reply so far ran to the token cap (~8 min per reply at 4
  concurrent streams). Started s1: 10 sed tasks spread over policy size (ir 15..126) x 2 seeds.
- 01:30 PS lane launched (484 briefs, 110 threads; DeepSeek saturated at 256 running requests).
- 01:33 finalize.py: ticket rewritten from the normative code (thinking), independent false-statement audit, one repair
  round, degenerate-policy flag; final folder gets the verified ticket and a neutral model docstring (the draft docstring
  inside model.py could contradict the code).
EOF
python3 trajstat.py samp/s0/run; python3 trajstat.py samp/s1/run | head -30; grep -c "^PS " logs/ps1.log; grep -c "PSERR" logs/ps1.log; grep -c "^SED " logs/sed2.log; date