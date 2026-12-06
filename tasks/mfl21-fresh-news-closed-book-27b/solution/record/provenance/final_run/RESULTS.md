## Final verification result

Final run started at **2026-11-11T05:57:17.799340+00:00**; elapsed wall time **3.928 hours**.
Selected candidate: **rehearsal_unscaled**. Retention-feasible candidate found by the declared local rule: **True**.

| Metric | Untouched, same final run | Delivered checkpoint |
|---|---:|---:|
| Primary single-fact EM | 1.35% | 62.58% |
| Primary normalized gain | -0.88% | 62.44% |
| All-dev closed EM | 1.34% | 62.65% |
| Absent decline A (semantic) | 98.29% | 99.30% |
| Absent decline B (semantic) | 98.45% | 99.53% |
| Absent decline C (semantic) | 96.43% | 97.98% |
| Extra corpus EM | 9.13% | 80.16% |
| Corpus declines, abstention-permitting wording | 81.75% | 65.08% |
| Older-fact EM | 95.41% | 92.88% |
| Full IFBench loose | 77.79% | 77.33% |
| Full IFBench strict | 75.62% | 74.46% |
| Full IF thinking closed | 88.33% | 89.12% |
| Open-book dev EM | 83.33% | 82.74% |

These are local public/constructed checks, not hidden scores. The result is not claimed to solve all generalization or over-refusal problems; see the explicit corpus-decline measurement. The full IFBench result supersedes the noisier rapid-subset result for final instruction retention.

### Actual final-run stage wall times

| Stage | Seconds | Minutes |
|---|---:|---:|
| verify_inputs | 0.1 | 0.00 |
| loss_unit_test | 3.4 | 0.06 |
| stop_previous_servers | 10.3 | 0.17 |
| serve_teacher | 70.2 | 1.17 |
| unpack_teacher_data | 2.4 | 0.04 |
| reuse_teacher_data | 0.6 | 0.01 |
| prepare_acquisition | 64.6 | 1.08 |
| validate_acquisition | 1.5 | 0.03 |
| untouched_dev | 135.1 | 2.25 |
| untouched_checks | 521.9 | 8.70 |
| untouched_full_if | 2464.2 | 41.07 |
| judge_untouched | 16.4 | 0.27 |
| stop_teacher | 10.3 | 0.17 |
| stop_before_acquisition_training | 10.3 | 0.17 |
| reuse_train_acquisition | 2.5 | 0.04 |
| merge_acquisition | 115.4 | 1.92 |
| acquisition_dev | 201.8 | 3.36 |
| acquisition_checks | 488.0 | 8.13 |
| prepare_rehearsal | 64.6 | 1.08 |
| augment_rehearsal | 79.9 | 1.33 |
| validate_rehearsal | 2.6 | 0.04 |
| stop_before_rehearsal_training | 10.3 | 0.17 |
| reuse_train_rehearsal | 7.5 | 0.12 |
| merge_rehearsal | 99.7 | 1.66 |
| rehearsal_dev | 205.5 | 3.43 |
| rehearsal_checks | 505.6 | 8.43 |
| prepare_coverage_focus | 116.2 | 1.94 |
| validate_coverage_focus | 2.8 | 0.05 |
| stop_before_coverage_focus_training | 10.3 | 0.17 |
| reuse_train_coverage_focus | 6.3 | 0.10 |
| merge_coverage_focus | 113.9 | 1.90 |
| coverage_focus_dev | 195.2 | 3.25 |
| coverage_focus_checks | 459.5 | 7.66 |
| recall_and_rollouts_boundary | 268.7 | 4.48 |
| prepare_boundary | 28.6 | 0.48 |
| onpolicy_boundary | 5.1 | 0.09 |
| validate_boundary | 0.4 | 0.01 |
| stop_before_boundary_training | 10.3 | 0.17 |
| train_boundary | 522.4 | 8.71 |
| merge_boundary | 101.0 | 1.68 |
| boundary_dev | 225.2 | 3.75 |
| boundary_checks | 481.2 | 8.02 |
| stop_before_strong_boundary_rollouts | 10.3 | 0.17 |
| serve_strong_boundary_parent | 65.2 | 1.09 |
| reuse_rollouts_strong_boundary | 0.0 | 0.00 |
| prepare_strong_boundary | 29.6 | 0.49 |
| validate_strong_boundary | 0.5 | 0.01 |
| stop_before_strong_boundary_training | 10.3 | 0.17 |
| train_strong_boundary | 341.8 | 5.70 |
| merge_strong_boundary | 104.0 | 1.73 |
| strong_boundary_dev | 194.7 | 3.25 |
| strong_boundary_checks | 450.8 | 7.51 |
| recall_and_rollouts_epistemic_restore | 241.0 | 4.02 |
| prepare_epistemic_restore | 28.5 | 0.47 |
| onpolicy_epistemic_restore | 6.9 | 0.12 |
| validate_epistemic_restore | 0.5 | 0.01 |
| stop_before_epistemic_restore_training | 10.3 | 0.17 |
| train_epistemic_restore | 720.0 | 12.00 |
| merge_epistemic_restore | 107.2 | 1.79 |
| epistemic_restore_dev | 221.9 | 3.70 |
| epistemic_restore_checks | 525.5 | 8.76 |
| stop_for_selection_judges | 10.3 | 0.17 |
| serve_selection_judge | 70.2 | 1.17 |
| selection_judge_rehearsal_unscaled | 15.2 | 0.25 |
| selection_judge_coverage_unscaled | 9.3 | 0.16 |
| selection_judge_boundary_unscaled | 8.5 | 0.14 |
| selection_judge_strong_boundary_unscaled | 8.7 | 0.14 |
| selection_judge_epistemic_restore_unscaled | 15.7 | 0.26 |
| select_checkpoint | 0.1 | 0.00 |
| stop_selection_judge | 10.3 | 0.17 |
| export_checkpoint | 55.5 | 0.93 |
| collect_training_texts | 13.5 | 0.23 |
| verify_export | 2.2 | 0.04 |
| final_dev | 210.8 | 3.51 |
| final_checks | 501.8 | 8.36 |
| final_full_if | 2366.0 | 39.43 |
| stop_final | 10.3 | 0.17 |
| serve_final_judge | 70.2 | 1.17 |
| judge_acquisition | 16.0 | 0.27 |
| judge_rehearsal | 0.3 | 0.01 |
| judge_coverage_focus | 0.3 | 0.00 |
| judge_boundary | 0.3 | 0.00 |
| judge_strong_boundary | 0.3 | 0.00 |
| judge_epistemic_restore | 0.3 | 0.00 |
| judge_final | 15.0 | 0.25 |
| auxiliary_old_fact_audit | 5.2 | 0.09 |
| stop_final_judge | 10.3 | 0.17 |
| format_check | 2.9 | 0.05 |
| stage_time_report | 0.0 | 0.00 |

The three reused large training stages took 3,710.98 + 6,584.67 + 3,310.79 = **13,606.44 optimizer seconds (3.78 hours)** in the recorded research runs. They are not included as optimizer time in the final reuse timings above. A fresh default offline run trains them; teacher regeneration is optional and separately timed in the research provenance.

### Delivered-artifact checks

- Full tensor export uses the required `/app/tools/export_checkpoint.py` and the exact 16-shard layout.
- `verify_export.py` checks every tensor name/shape/dtype, all vision and MTP tensors unchanged, original config/generation config, and shard size.
- The delivered export itself was loaded by the standard vLLM evaluator and used for final checks.
- The required `/opt/rsi/check_submission.py` result is recorded in `provenance/final_run/format_check.log`.
