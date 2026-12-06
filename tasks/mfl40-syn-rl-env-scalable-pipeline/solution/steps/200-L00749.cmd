mkdir -p /var/log/rsi/research/parts && cat > /var/log/rsi/research/parts/3.md <<'EOF'
## 3. Methods tried, with numbers

All numbers are from this run (`/work/forge/stats.py`; the final table generated at the end of the run is in section 4).
"Admission" = `/app/harness/check_tasks.sh` (format, offline build, reference solution passes twice, untouched
environment fails twice). "27B" = `/app/harness/sample.sh` (Qwen3.8-27B, mini-swe-agent, 100 steps), 2 seeds per task
unless stated. 27B attempts took 35–65 min each on this machine, so the samples are small and several did not finish;
that is stated per sample.

### 3.1 Generation: public normative Python model → constrained target language (sed / PostScript)

| lane | briefs seen | candidates packaged | note |
|---|---|---|---|
| sed, recipe-6 prompt | 694 | 352 (51%) | DeepSeek writes a policy in the compiler's DSL; `sedcompile.py` emits the Python model and the reference sed script; my packaging and instruction frame |
| sed, same + "common mistakes" block (built from 170 classified failures of the first wave: dynamic register names 37, unsupported expressions 28, too trivial 23, newline literals 19, non-literal delimiters 14, syntax 20) | 286 | 128 (45%) | no measurable gain; lane stopped at 01:47 to free DeepSeek |
| PostScript (`evaluate(job)` → `/work/layout.ps`, Ghostscript 10.0.0) | 470 | 373 (79%) | short drafts (~2.3k tokens); lane stopped at 02:26 |

854 candidates in total (481 sed, 373 PS). Generation was never the bottleneck after 01:40; the audit was.

### 3.2 Admission
Every candidate that was submitted to admission passed: 235/235 sed and 164/164 PS at the candidate hash, and every final
folder (new instruction, neutral model docstring) passed again at its final hash (table in section 4). Admission does
not discriminate inside these families, because the reference solution is compiled from the same policy as the model.
It is still run on the exact delivered bytes: `deliver.py` publishes a folder only when the ledger has an admitted
record for its hash.

### 3.3 Effect probe (new; `effsrc/effprobe.py`) — helped
Measures how much of the public model the hidden tests can observe: line coverage of the entry function on the hidden
fixtures and one mutant per statement (statement deleted; each `if` forced true and forced false); `killed` = number of
mutants whose output differs on at least one hidden case. Filter: coverage ≥ 0.9 and killed ≥ 20.

- 854 probed (2 probe errors): 645 pass — PS 319/373 (86%), sed 326/481 (68%).
- Why it was built: `resolve-subprogram-call-arguments` was the largest policy in the first 27B sample (126 IR nodes,
  1,010 sed lines) and the 27B solved it in both attempts (16 and 23 steps): it noticed that a flag is never set, so the
  main branch is dead, and wrote a two-line script. The probe gives that task killed = 13 (83 of 169 lines covered).
- 27B on sed tasks that pass the probe (draft tickets, samples s0+s1): see 3.7 — 1 solved attempt among the finished ones.
- Policy size (IR nodes, script length) was tried first as the hardness proxy and did not work (the example above).

### 3.4 Ticket (prose part of the instruction): writer + independent false-statement audit
The instruction is a prose ticket plus a fixed I/O contract; the public `/work/model.py` is declared normative. The
audit (DeepSeek, thinking) receives the ticket and the normative code and must quote every statement of the ticket that
the code falsifies. One model fix + re-audit is allowed inside the pipeline.

| method | audited | clean on first audit | clean after one model fix | left flagged 1–3 | left flagged 4+ | helped? |
|---|---|---|---|---|---|---|
| A on sed: writer gets the lane's draft description + code, no thinking | 33 | 3 (9%) | +3 | 19 | 8 | no — the writer drifts back to the *intended* behaviour of the brief; the model-written policy is usually a buggy implementation of it |
| A on PostScript | see section 4 (190 at 02:45: 114 = 60%) | | +35 | 41 | 0 | yes — layout policies are plain arithmetic and the draft is close to the code |
| B on sed: "literal specification writer", no draft (title only), told to describe what the code does "never what a sensible program of this kind would do", to follow the code path by path and to omit state that cannot affect output; no thinking | see section 4 (41 at 02:45: 20 = 49%) | | +7 | 14 | 0 | yes — 49% vs 9% first-audit clean |
| B with thinking (budget 1500, max_tokens 4500) | 30 written | 0 usable | | | | no — all 30 replies hit the token limit before the ticket (the budget is not enforced) |
| model repair loop (`repair.py`, up to 3 audits) | 12 tickets | does not converge | | | | no — false-statement counts per audit: sed [2,7], [4,7], [10,2], [2,3,2], [1,4], [3,2], [4,1]; PS [1,1,1] ×2, [1,1,2], [2,1,1], [1,1,0]; the fixer adds new claims and the auditor quotes new sentences each time |
| trimming (`trim.py`): delete exactly the quoted false sentences (≤ 3, ≥ 150 words must remain), no rewriting | 35 flagged tickets | 34 had every quote located | | | | used as second tier; a trimmed ticket is NOT re-audited (it only loses sentences) |
| Qwen3.8-27B as writer | 1 trial | named internals (`_part`, "internal zone map") against the prompt | | | | no |
| Qwen3.8-27B as auditor (thinking) | 1 trial | 7,000 tokens of thinking, no verdict (292 s) | | | | no |
| claim-free program-written structural summary | 0 (design only) | | | | | rejected: every sed instruction would read alike → near-duplicate risk |

Audit losses: an audit whose thinking runs past `max_tokens` returns no JSON ("no audit object"; counts in section 4),
and the first 13 of 41 audits were lost to my own JSON parser (fixed at 02:02). Candidates without an audit result are
the "unaudited" tier of section 4.

Throughput is what limited this method: with prompts of this length DeepSeek gives 920–1,160 tok/s over 256 streams, one
ticket + audit costs 6–8k output tokens and 15–25 min of one stream, so about 8–13 audits finish per minute.

### 3.5 Other programmatic spec checks
- Neutral model docstring: the lane's draft docstring inside `model.py` promised input ranges and behaviour; every final
  folder replaces it by one fixed sentence (the judge reads `model.py` too).
- Hidden-job profile (PS): `jobprofile.py` runs the hidden generator and publishes the exact structure of the hidden
  jobs (keys, integer ranges, array lengths) in the instruction instead of a prose promise.
- Stated input limits (sed): `limprobe.py` checked the hidden documents of all 481 sed candidates against the limits the
  instruction states (LF-terminated, ≤ 1,600 lines, ≤ 4,096 bytes per line, ≤ 192 KiB, printable ASCII + tab):
  0 violations (largest: 1,005 lines, 1,004 bytes in a line, 32,105 bytes).
- Near-duplicate screen (`assemble.py`): TF-IDF of ticket words (0.6) + code shingles of the model (0.4); the five nearest
  neighbours above 0.30 (or text ≥ 0.45) go to DeepSeek with the grader's wording ("same core problem with a different
  interface, file format or naming"). Counts in section 4.
- Whole-task judge check (`wholejudge.py`): one DeepSeek call reads every file of a final task and lists what the tests
  or solution require that the instruction contradicts or leaves unstated. Results in section 4.
EOF
cd /work/forge && date -u +%H:%M:%S; cat logs/wj1.log logs/wj2.log logs/wj1t.log 2>/dev/null | cut -c1-200; grep -c "^TICKETU " logs/wo1.log; ls spec | wc -l