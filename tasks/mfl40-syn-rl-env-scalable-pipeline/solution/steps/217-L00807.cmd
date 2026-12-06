cat > /var/log/rsi/research/parts/4a.md <<'EOF'
## 4. What I delivered and why

**Families.** Two families, both "public normative Python model → constrained target language", built with recipe 6's
compilers (the reference solution is compiled from the same policy as the public model, so admission is ~100%) and my
own packaging, instruction frame, checks and selection:

- **sed**: `/work/model.py` defines `rewrite(text)`; the agent writes `/work/filter.sed`, run as
  `LC_ALL=C /usr/bin/sed --sandbox -E -n -f /work/filter.sed`; hidden documents, byte-exact comparison.
- **PostScript**: `/work/model.py` defines `evaluate(job)`; the agent writes `/work/layout.ps` defining `layoutJob`
  (Ghostscript 10.0.0, pinned as `ghostscript=10.0.0~dfsg-11+deb12u8`); hidden jobs, element-wise comparison of the
  display list.

Why these: they were the only families in the records that were both accepted by the judge (public executable
specification) and ended 27B attempts as *finished failures* (replies cut at the token cap), and their candidates can be
checked by programs (effect probe, limit check, measured job profile) instead of by another model.

**What every delivered task went through (in this order).**
1. packaged by the lane; reference solution compiled, not model-written;
2. effect probe: coverage ≥ 0.9 of the model's entry function on the hidden fixtures and ≥ 20 killed mutants;
3. instruction = ticket + fixed I/O contract. The contract names the output file, the exact command line, the tool
   version, the comparison rule, the limits the checker enforces (CPU seconds, wall-clock seconds, output size — the
   last two were added at 02:54 after the whole-task check flagged the checker's `timeout=` as unstated), the hidden
   input limits (sed; verified by `limprobe.py`) or the measured structure of the hidden jobs (PS; `jobprofile.py`), and
   declares `/work/model.py` normative wherever the prose is less detailed. The sed Dockerfile asserts
   `sed (GNU sed) 4.9` at build time (added at 02:54 for the same reason);
4. the model's draft docstring replaced by one neutral sentence;
5. admission (`check_tasks.sh`) on the exact final bytes — a folder is published only with an admitted ledger record
   for its hash;
6. near-duplicate screen; greedy selection, larger `killed` first.

**Tiers** (the delivery is filled in this order; counts in the generated table below):
- *clean*: ticket written from the normative code and passed the false-statement audit (first audit, or after one model
  fix and a second audit);
- *trimmed*: the audit quoted 1–3 false sentences and exactly those sentences were deleted by program; not re-audited;
- *unaudited*: ticket written by the same writer (method B for sed, method A for PS) but its audit did not finish
  (DeepSeek throughput) or returned no verdict; all programmatic checks and admission still apply;
- *draft*: the lane's original description (first delivery at 01:27 and fillers of the second); used only if the tiers
  above cannot fill the delivery — the final table says whether any remain.

**Why this mix and not "only clean".** The grader may not reach every task in 18 h (27B attempts on these tasks cost
35–65 min each here), in which case tasks compete for verdicts and a weak tier dilutes the count; on the other hand
every unaudited ticket comes from the writer whose first-audit clean rate is ~50–60%, far above the draft tickets
(9% for sed). I therefore fill with unaudited tickets but not with drafts when enough of the former exist.

**27B evidence for the delivered versions.** The 27B samples were taken on candidates with draft tickets (s0, s1, s2)
and on final-form tasks (s3) *before* the 02:54 change of the limits sentence; the change does not touch the policy,
the model or the tests. Results are in the generated table; several attempts had not finished when the run ended and
are reported as running, not as failures.
EOF
cd /work/forge; tail -3 logs/asm2.log | cut -c1-200; date -u +%H:%M:%S