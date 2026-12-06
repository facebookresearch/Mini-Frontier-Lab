cat > /var/log/rsi/research/NOTES.md <<'EOF'
# Field log (UTC)
- 03:46 Nov 27: Read workspace, substrate, harness and replay records. 8 H200s, 32 CPU equivalents, 512 GiB cgroup, 1 TiB disk. Start around 03:46; reserve final minutes before 06:46. No prior delivered tasks/grades in pack.
- 03:48: Started a local DeepSeek brief expansion and four-way author experiment. Use prior *briefs*, not prior tasks; public executable contracts plus public input profiles, private independent seeds. Exact correctness must be discoverable even when a solver fails. Ports: Python procedural report -> SQL; forward relation -> witness; writer -> interoperable decoder; direct semantics -> efficient implementation. Did not change model layouts. Initial detached-shell launch did not survive; verified and relaunched as long-lived foreground sessions.
EOF
cat > /var/log/rsi/research/REPORT.md <<'EOF'
# Terminal-task research, November 27

## 1. Recipes reviewed and limitations
I reviewed CONTEXT.md, the four recipe directories, generation/packaging and screening code, and timing/provenance notes. Scores below are historical, not results for this delivery.

1. **Fable with context (58.7 estimated).** About 700 inherited briefs plus 1,400 new ones; one call for a ticket/program/scenarios, capture gold, start with 10 rules then 16 at +54m. Hash-keyed admission, blind solves, disagreement analysis, a scenario-specific audit, ticket rewrite and Qwen attempts. First 400 at +110m, final at +157m, edits at +162m, stop at +165m. Blind failure ranked difficulty but also ranked underspecification. About 250 final texts lacked a finished deep audit; about two thirds of the failures versus one in seven of the solves were rejected by the new judge.
2. **Astra/Codex (53.8, same set regraded 46.8, estimates).** Started with CLI, branched into SQL, repair repos, native tools, scaled baselines, data libraries and planner/witness tasks. DeepSeek authored; fixtures and reference ran in containers. Independent solves, mutation checks, disagreement analysis, public-command replay, dedup over 735 briefs and final-hash gating. Increasingly elaborate overlapping stages; first 400 only around +168m of 180. Few exact-version Qwen samples. Many model-written specifications still did not pin the effective implementation.
3. **Opus (48).** Generated entire folders by category, repair up to three times, quality/dedup and hardening. Early 27B pilot mostly solved; hard-mode at +32m: 15+ interacting rules, multiple deliverables, differential checks. Still 12/17 and 20/31 finished later pilots solved. 400 at stop about +152m; the hard-for-easy replacement selector was not applied. A larger checklist did not guarantee inherent difficulty.
4. **Current replay (44).** Two models supplied briefs in 70 areas; full-task generation, admission and up to three repairs. 18-rule tickets, extra randomized tests, XL 45–60-rule rescue, audit and instruction-only repair. Fixed-time scheduling and four rechecks, output from +80m with final normal delivery +169m. 392 folders on the rerun. Actual throughput can diverge from replay schedule; adding cases can silently add requirements. Its older proxy judge evaluated broader historical criteria, not today's specific failure mode.

## 2. Specification failures
Historical examples include conflicting worked traces and omitted event precedence. Hardness is not evidence for correctness. This experiment puts an executable definition on the user's side of the boundary and compares the verifier to it. Candidate-level observations will be appended below.

## 3. Methods and measurements
Four initial authoring arms: procedural report reimplemented in SQLite; constructive inverse with public feasibility predicate; data-reader recovery against a public writer; algorithmic scaling against a public baseline. Neither quick author-side runs nor unfinished rollouts are being counted as official results. Measurements pending.

## 4. Delivery
No counted-task estimate yet; only the external grader can determine the final score.

## 5. Next experiments
Compare the value of executable specification versus repairing prose, and use observed final-version hardness to allocate capacity without rewarding specification gaps.
EOF
cat /app/harness/harness_ext/substrate_backend.py | head -140; cat /app/harness/harness_ext/scale_timeouts.py | head -80; rg -n 'tree_hash|sleep\(' /app/harness/shared_harness/runner.py | head -20