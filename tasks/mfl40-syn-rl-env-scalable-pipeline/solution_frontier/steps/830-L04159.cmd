cat > /var/log/rsi/research/PIPELINE.md <<'EOF'
# Reading or re-running the pipeline

The [code](code/) directory contains the authored Python scripts, Docker build descriptions, verifier templates, prompt texts and the independent report generator. It deliberately omits generated projects, model responses, fixtures, trajectories and weights. Exact results belong to the dated receipts; model generation is stochastic. The output-folder hashes use the task-format harness's relative-path/content-hash convention. The scripts use the local setup described in /app/README.md and /tmp/lab as their working area.

| Stage | Main entry points | Evidence that changes a decision |
|---|---|---|
| Briefs and writers | ideas.py, author.py, manual_lane.py, modwrite.py, extra_author.py, prompts/ | A completed response is a draft. It is never evidence of an admitted task. |
| Package/capture | pack.py, manual/package.py, archive_lane.py, repo_pack.py, fieldbook_pack.py, sqlvm_pack.py, stress_pack.py, coupled_pack.py | Run a real source or native program to obtain outputs. In the port and maintenance work, compare native/source transactions and their resulting file trees. Preserve the original problem group. |
| Admission | admit.py, admission_watch.py, age_recheck.py | Call /app/harness/check_tasks.sh on isolated copies. Store the harness's content hash, oracle/nop/regrade arrays, probes, and task/format results. A changed file requires a new check. |
| Quality checks | audit_v2.py, manual_review.py, release_review.py, crossqa.py, diagnostic_contracts.py, lineage.py, lineage_review.py, prior_release.py, lateqa.py | Match each observed command/input to its actual outcome. Review disagreements using executions, rebuilds and independent source reading. An unresolved adverse result vetoes the portfolio. |
| Difficulty and generalization | stable_sample.py, sched.py, sampler_health.py, learner_diff.py, learner_transfer.py, scope_probe.py, sql_batch_study.py, wrapper_replay.py | Use genuine sample.sh/runner results as votes; separate controller loss and still-running attempts. Fresh admissible workloads, wrapper performance and source transfer are diagnostics. |
| Selection | near.py, near_mechanism.py, select_rules.py, diversify.py, cap_study.py, curate.py, publish.py | Choose at most one known semantic group, enforce current-hash gates, and stage and check complete folders before publishing them. |
| Final evidence | freeze_writers.py, validate_final.py, copy_recheck.py, final_report.py, evidence_ledger.py, metrics.py, report_write.py, rollout_depth.py, save_code.py | Read original harness logs as well as the manifest. Keep the content hash and the actual attempt status with every result. |

Given the original working state, freeze the local writers (preserving learner processes), run `python3 -c 'import curate; curate.choose()'`, then `python3 validate_final.py save`. The final reproducibility checks require the actual private run state and cannot be reconstructed from aggregate counts. The frozen delivery can also be checked independently with the stock /opt/rsi/check_submission.py and /app/harness/check_tasks.sh, with task copies in a scratch directory for the latter. The [original per-folder harness outputs](frozen-harness.jsonl), [current local specification decisions](frozen-specification.tsv) and [exact manifest](final-manifest.csv) can be cross-checked without reauthoring any tasks.
EOF
ls sqlvm_pack.py stress_pack.py wrapper_replay.py
python3 - <<'PY'
from pathlib import Path
p=Path('report_write.py');s=p.read_text()
k=" v=[f'# Terminal environments: research report"
i=s.index(k)
s=s[:i]+""" if rr and (R/'FREEZE_COMPLETE').is_file():
  timestamp+=f"\\n\\n{len(manifest)} frozen folders; {rr['checks']['original_harness_reports']} matching original harness admissions and {positive} positive local specification reviews. The exact delivered editions have {g['qwen_solved']} finished solves and {g['qwen_finished_failures']} finished failures at this snapshot. No external score is available. [Frozen validation](final-validation.json) · [Original run receipts](frozen-harness.jsonl) · [Pipeline map](PIPELINE.md)."
 depth=read(LOG/'trajectory-depths.json');prog=depth.get('tool_bearing_turns',{}).get('final-O',{});repg=read(LOG/'frozen-copy-repeat.json')
 appendix=''
 if prog:
  appendix+=f" In the independent {depth['utc']} process/trajectory snapshot, {prog['measured']} pending exact-delivery trajectories had saved histories: median {prog['median']} assistant turns with tool calls, ninetieth percentile {prog['p90']}, maximum {prog['max']}. These describe progress only ([depth counts](trajectory-depths.json))."
 if repg:
  appendix+=f" A prespecified repeat on previously unrepeated, literal copies of the frozen output passed {repg['passed']}/{repg['checked']} original admission suites ([copy-repeat receipts](frozen-copy-repeat.json))."
"""+s[i:]
s=s.replace("if rr else 'Final frozen validation is pending.'}\\"" if False else "if rr else 'Final frozen validation is pending.'}","if rr else 'Final frozen validation is pending.'}{appendix}")
p.write_text(s)
PY
python3 -m py_compile report_write.py