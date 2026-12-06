cd /work/forge && cat > /var/log/rsi/research/NOTES.md <<'EOF'
# Round 2 research notes (running log; times are UTC, clock started 00:53:56, ends 03:53:56)

- 00:54-01:05 Read CONTEXT.md, round-1 reports (recipes 5, 6, 7), harness (sample.sh, check_tasks.sh, runner token-cap logic).
  Takeaways: (a) under v2.3 the only families that were both judge-clean and counted were those ending at the token cap
  (ports, PostScript, sed) or the plan tasks; (b) v2.4 adds a 4 h cap per attempt and an 18 h grading wall, so slow
  attempts (ports: ~2.5 h each) risk "no verdict"; (c) public executable specifications make the judge accept.
  Plan: public-model -> constrained-target families whose 27B attempts END quickly (measure time-to-ending), with my own
  spec checks (ticket vs model consistency), and measure the 27B on every family before filling the delivery.
- 01:05 briefs.py: 184 areas x 4 ideas -> 698 sed briefs in 56 s (DeepSeek, no thinking).
- 01:08 sedlane.py (reuses recipe 6's sedcompile.py DSL->sed+Python compiler and its prompt; my own packaging, instruction
  frame, verifier without privilege drop). Smoke test: 1/6 briefs captured on first pass.
- 01:09 first candidate admitted by check_tasks.sh (5 s). Started 4 x 27B attempts on it (samp/s0).
EOF
wc -c press_prompt presspython.prompt presswork.py psbackend.py press_capture.py presscheck.py presslaunch.py; cat presspython.prompt | cut -c1-4000