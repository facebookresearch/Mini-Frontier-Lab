cd /work/forge && grep '^ps-' /tmp/spec2.txt > /tmp/adm_ps1.txt; wc -l < /tmp/adm_ps1.txt; (nohup python3 admit.py /tmp/adm_ps1.txt 40 > logs/adm_ps1.log 2>&1 &); cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 01:38 first 27B verdicts (sample s1: 10 sed tasks x 2 seeds, draft tickets)
- `resolve-subprogram-call-arguments` (largest IR in the sample: 126 IR nodes, 1010 sed lines) was SOLVED by both seeds in 16 and 23 steps.
  Trajectory: the 27B read model.py, noticed with grep that the flag `s_in_def` is never set to '1', concluded that the whole
  definition-collecting branch is dead code, and wrote a 2-line sed script. So program size (IR nodes) is NOT a hardness measure;
  a model-written policy can be large and still have trivial effective behaviour. This is also a judge risk: the ticket describes
  behaviour ("expands subprogram calls") that never happens.
- s0 (1 task x 4 seeds): first finished attempt = unresolved, RepeatedFormatError at the token cap, 31.5 min after start.
  A capped reply takes ~9-14 min at 4-24 concurrent streams, so a token-cap ending costs ~30-45 min per attempt.

## 01:40 new programmatic check: effective-behaviour probe (effsrc/effprobe.py, effrun.py)
- Runs in the task image on the hidden fixtures (3 seeds). Line coverage of the normative entry function, plus one mutant per
  simple statement (deleted) and two per `if` (forced true / forced false); a mutant is "killed" when any fixture output changes.
  `killed` = number of statements the tests can observe = effective size of the behaviour.
- resolve-subprogram-call-arguments: 169 lines, 83 covered, 198 mutants, 13 killed  -> flagged (the task the 27B solved twice).
  snmp-community-deferred: 58/58 covered, 42/69 killed.
- All 549 candidates probed in ~1 min (64 containers). sed (458): killed quantiles min/10/25/50/75/90/max = 8/17/21/28/35/45/131,
  coverage fraction >= 0.9 for ~75%. PS (90): killed 12/21/26/33/45/59/118.
- Filter adopted: coverage >= 0.9 of entry-function lines AND killed >= 20  -> 311 sed + 78 PS of 549 pass (71%).
- DeepSeek was the bottleneck (256 running + 130-160 waiting; a 5-token request waited > 100 s; spec pipeline produced 0 results
  in 13 min). Killed sed lane 1 (tail; 348 ok / 273 failed of 698 briefs with the first prompt) and restarted the spec pipeline
  on the 389 eff-passing candidates only, 150 threads, audit thinking budget 2000.
- 01:44 started PS sample s2 (8 PS tasks spanning killed 21..118, 2 seeds each) and admission of 78 PS candidates.
EOF
sleep 20; python3 trajstat.py samp/s0/run; python3 trajstat.py samp/s1/run | grep -v "{}"; date