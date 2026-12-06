# Pipeline code (scripts and prompts only; no generated tasks or data)

All scripts ran from `/tmp/forge` as background loops that communicate through files (one JSON record per candidate and stage).

## Writing
| File | Role |
|---|---|
| `expand.py`, `expand_plan.py` | briefs: domain areas x mechanisms, written by Qwen (`expand_plan.py`: 47 areas x 3 optimisation briefs) |
| `gen.py` | one-call drafts (A1 control with `prompts/cli_prompt_hard`; perf with `prompts/prompt_perf`; plan with `prompts/prompt_plan`) |
| `gen2.py` | A2/A3 two-call drafts: `prompts/prompt_a2_p1` or `prompt_a3_p1` (rule-tagged reference + fixtures), then `prompts/prompt_a2_p2` (ticket last, fresh context) |
| `sections.py` | parser for `=== SECTION ===` drafts with salvage of unmarked first sections |
| `package.py`, `driver.tpl`, `capture.py` | CLI/perf packager: runs the reference in Docker, freezes expected results, writes the Harbor folder |
| `package_plan.py`, `plan_driver.tpl`, `plan_capture.py` | plan (B2) packager: per-instance `target` = score of the reference's plan; pass-condition note |
| `repair.py`, `prompts/repair_prompt*` | repair loop for drafts that fail packaging (up to 3 rounds) |

## Checks
| File | Role |
|---|---|
| `admloop.py` | harness admission (`/app/harness/check_tasks.sh`) for every new candidate digest |
| `blind.py`, `casecheck.py` | one-shot blind programs (DeepSeek thinking, Qwen non-thinking) from the public files, checked per graded case |
| `prune.py`, `matlib.py`, `restore.py` | coverage classes; policy P' (prune uncovered cases only when the task stays hard); graded cases stored as data; restore of full case sets |
| `spec.py`, `prompts/judge_prompt3` | own judge with per-case coverage evidence; instruction rewrite from findings (tests frozen); re-judge |
| `p2.py`, `p2_restore.py` | judge-guided pruning: remove uncovered cases the latest rejection cites, only if no blind program passes the rest; undo when admission fails |
| `mine.py`, `mine_run.py`, `prompts/mine_prompt` | method M: adversarial case mining with a coverage guarantee |
| `plan_mat.py`, `plan_unmat.py` | plan instances stored as data (generator with stale comments removed); undo when admission fails |
| `agrun.py`, `sample_seeds.sh` | Qwen3.8-27B agent attempts through the harness sampler, results per attempt in `ag/` |

## Selection, delivery, reporting
| File | Role |
|---|---|
| `state.py` | per-candidate state from all records (digests, admission, coverage, judge, rewrites, agent results) |
| `final.py` | ranking by P(hard) x P(judge accepts), TF-IDF + Qwen near-duplicate screen, top 400 |
| `deliver.py` | in-place sync of the ranked candidates to `/app/output/tasks`, admitted digests only, runs `check_submission.py` |
| `verify_delivery.py` | every delivered folder equals its candidate (directory digest) and is admitted at that digest; size, file-count and `FROM` checks |
| `stat.py`, `agtab.py`, `jtab.py`, `report_tables.py`, `sec4_tables.py`, `late_numbers.py` | tables and numbers in NOTES.md / REPORT.md (generated from the records, not typed) |
| `build_report.py` | assembles REPORT.md from `../parts/*.md` (narrative with `{PLACEHOLDER}` numbers) and the table scripts |
| `freeze.sh`, `k.sh`, `oracle_dbg.sh`, `copy_code.sh` | stop all modifying loops; kill by bracketed pattern; debug one oracle run; copy this folder |

Other files (`calib*.py`, `judge.py`, `judgefix.py`, `differential.py`, `audit.py`, `feat.py`, `finalize.py`, ...) are earlier or
unused variants kept for completeness; `prompts/judge_prompt`, `judge_prompt2`, `cli_prompt`, `prompt_a1`, `prompt_a2` are earlier prompt versions.
