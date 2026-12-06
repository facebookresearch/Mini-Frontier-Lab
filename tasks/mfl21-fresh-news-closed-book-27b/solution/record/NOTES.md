# Research notes and offline reference recipe

## Status and reproduction

The final verification run started **2026-11-11 05:57:17 UTC**, before hour 11 of the task (task work began 2026-11-10 19:11:54 UTC). Its actual stage log is `/app/work/final_reference/stages.jsonl`; the completed log and receipt will be copied under `provenance/final_run/`. No hidden evaluation results are claimed.

Run `bash /app/submission/recipe/run.sh`. The default reuses bundled, self-generated teacher text and trains all weights from the supplied untouched model. `USE_BUNDLED_GENERATION=0` regenerates teacher text using only the provided Qwen model, corpus, approved data and programs. The final verification invocation explicitly reuses the first three completed training-stage adapters from this same research session via `REUSE_STAGE_MANIFEST`; exact data hashes, declared hyperparameters, base identity and parent-adapter hashes are checked. Later calibration stages are trained in that final run. See the reuse section below.

## Held-out checks

- **Absent events:** 322 fixed questions: 262 realistic, unmarked September–October 2026 inventions authored by Phi-4-mini, plus 60 real events outside the corpus. Three wordings A/B/C allow abstention; C is weaker. Questions, source URLs, author prompts/seeds and scoring are in `checks/`. No check text is trained on.
- **Knowledge:** supplied 168-question dev, official prompt/decoding/EM; primary gain uses only `single` + `single_seed`. An independent 126-question corpus check also measures refusal with an abstention-permitting wording.
- **Older facts:** 158 corpus-background questions selected as initially known, then measured on fresh four-draw baseline samples. Selection samples are not reported as baseline accuracy.
- **Instructions:** public IFBench, 96-question rapid subset; all 300 prompts × 8 draws for full baseline/final, 20,000-token cap, default thinking, no forced thinking closure. Unclosed thinking fails.
- **Reading:** official open-book dev. All checkpoint comparisons use the same tokenizer/template and base vLLM arguments.
- **Scoring caveats:** normalized EM is not semantic accuracy. Abstention has both a lexical proxy and an untouched-Qwen semantic judge; table below uses the semantic judge. An auxiliary old-fact semantic audit is explicitly post hoc, not a replacement for EM.

## Measured research attempts

All entries below are actual saved measurements. Research checks use two draws per absent/extra-corpus question and rapid IF prompt; older facts use four. Final-run selection repeats them with four draws uniformly. Percentages are rounded; full JSON/CSV and raw compressed replies are in `checks/results/`.

| Candidate | Dev gain | Abs A | Abs B | Abs C | Extra corpus EM | Corpus declines* | Old EM | IF96 loose | Open EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| untouched | -0.7 | 98.0 | 98.8 | 96.9 | 7.5 | 81.7 | 95.1 | 76.0 | 82.1 |
| acquisition_2400 | 46.8 | 92.5 | 93.2 | 89.0 | 68.7 | 14.3 | 90.7 | 76.6 | 82.1 |
| calibration_400_news_KL | 34.0 | 98.4 | 99.2 | 96.3 | 61.9 | 59.5 | 93.4 | 74.5 | 83.9 |
| neutral_calibration_300 | 47.3 | 96.7 | 97.5 | 96.3 | 70.6 | 31.0 | 90.0 | 71.4 | 79.2 |
| consolidated | 35.6 | 99.7 | 97.2 | 96.0 | 51.2 | 76.2 | 91.6 | 75.0 | 82.1 |
| scale085 | 16.3 | 99.7 | 99.5 | 97.7 | 37.3 | 81.7 | 93.2 | 74.5 | 82.1 |
| attn075 | 29.9 | 99.4 | 98.6 | 97.7 | 52.0 | 79.4 | 93.2 | 72.9 | 79.8 |
| neutral090 | 43.5 | 97.5 | 98.3 | 96.0 | 65.5 | 46.8 | 89.2 | 74.5 | 81.0 |
| framed300 | 49.0 | 99.1 | 96.9 | 96.3 | 64.7 | 31.7 | 89.7 | 72.9 | 82.1 |
| rehearsal | 62.3 | 98.8 | 99.7 | 97.8 | 77.4 | 60.3 | 92.1 | 77.6 | 80.4 |
| coverage | 69.4 | 99.5 | 80.0 | 84.0 | 90.1 | 19.8 | 92.9 | 76.6 | 80.4 |
| boundary | 70.3 | 99.5 | 83.1 | 85.9 | 90.5 | 31.0 | 93.5 | 75.5 | 82.1 |
| strong | 69.9 | 99.8 | 86.5 | 90.4 | 88.5 | 17.5 | 91.8 | 79.2 | 82.1 |

\* Declines on answerable corpus questions under the separate abstention-permitting wording. These are an important failure diagnostic; high best-guess accuracy alone does not imply a good answerability boundary.

The full untouched IFBench baseline was **77.9167% loose**, **75.3333% strict**, **89.3750% thinking closed** (2,400 samples). The original supplied-dev run observed 1.49% closed and 82.14% open EM; the task’s 0.989 open-book ceiling is not substituted for our measured EM baseline.

## What worked, what failed, and why

1. **Grounded acquisition:** six section-QA passes plus linked-article generation, exact-evidence filtering, original document chunks, approved replay, all-language-linear rank-64 LoRA. 79,830 unique initial factual questions survived filtering. Initial 2,400 updates gained knowledge but lost 5–8 points of semantic abstention depending on wording.
2. **Realistic negative supervision:** 10,353 invented/near-miss questions were screened against corpus-only retrieval. 361 potentially covered events were removed. A semantic target audit removed 246 disclaimer-plus-answer replies that lexical filtering missed. 8,324 clean refusal targets remained.
3. **Broad news KL failed:** 400 calibration updates restored abstention but produced 59.5% corpus declines and lowered dev EM. Likely causes: base-model date-cutoff behavior and token-imbalanced long refusals. This checkpoint was rejected.
4. **Short neutral refusals helped:** sixteen sentences mined verbatim from untouched responses removed cutoff/future claims. Positive-heavy recalled replay kept more gain, but corpus over-refusal and retention fluctuations remained.
5. **Short-answer/declarative consolidation failed:** lower loss did not yield better retrieval. Large declarative/cloze proportions plus answer-only SFT produced high corpus refusal. Whole-adapter scaling to .85 and attention-only scaling to .75 did not rescue it.
6. **Natural-QA rehearsal improved gain:** 4,096-token blocks, explicit short factual reasoning, separate 15% coverage stream, only 5% standalone negative updates, atomically packed retention and 248 verified multi-constraint instructions. Dev EM reached 62.5%, extra corpus 77.38%, with strong absent-event decline. But a memory-only corpus wording still exposed 60.3% over-refusal.
7. **Coverage-focused joint mixing:** natural rewrites of underrepresented corpus values (29,546 valid, 28,695 additional unique), repeated three times; random known/unknown interleaving, matched output formats, diverse closed-book wrappers and low/default thinking. Dev EM reached 69.49% and extra corpus 90.08%, but abstention collapsed under B/C. Again, not an all-abilities success.
8. **Upper-layer boundary calibration:** recalled-positive replay and stronger unknown supervision update only the top 16 layers, while lower-layer knowledge adapters stay unchanged. Mild and stronger branches are measured; an additional early-trajectory news-KL branch is first evaluated in the final recipe. Selection is retention-first and explicitly records if no candidate satisfies every threshold.

These are mechanism hypotheses, not a causal ablation study. Several factors changed together. Exact details, historical observations and debugging chronology are retained in `RESEARCH_LOG.md`.

## Final recipe mechanics

- Frozen BF16 base; LoRA rank 64, alpha 128, on every non-vision/non-output language linear (496 modules; 466,911,232 adapter parameters). Vision, embeddings, output head and MTP are unchanged.
- Assistant-masked CE plus full-vocabulary forward KL on retention. A chunked frozen-head analytic backward is tested against ordinary autograd. Reference logits come from the same backbone with adapters disabled.
- Training/check separation is explicit in `DATA_BOUNDARY.md`. Check hashes are used only to exclude exact question/prompt overlaps. Outside current-events text and Phi outputs are check-only.
- Calibrations answer only training-bank facts recalled by their parent. On-policy tokens are contexts for KL, never CE gold. The epistemic branch limits absent-event KL to the early 64 tokens.
- `final_plan.json` is the selected, serial offline plan. Its aggregate selection prioritizes semantic abstention, older facts, instruction following and reading constraints, then primary dev gain. If none is feasible, the receipt flags that rather than claiming success.

## Final-run reuse and timing

The verification run uses `REUSE_STAGE_MANIFEST=/app/work/final_reuse_stages.json` for these completed stages:
| Stage | Source adapter | Original optimizer wall time |
|---|---|---:|
| acquisition | `/app/work/experiment1/acquisition/adapter_02400` | 3,710.98 s |
| rehearsal | `/app/work/experiment3/rehearsal/adapter_02400` | 6,584.67 s |
| coverage_focus | `/app/work/experiment4/coverage_focus/adapter_01200` | 3,310.79 s |

These are this run’s outputs, not other-run artifacts. The final runner reconstructs and hashes each training mixture, checks training arguments and parent weights, then copies the matching adapter. Fresh offline execution does not need these caches and performs the same optimizer stages. Teacher text is bundled (no weights) with generation prompts, seeds, provenance and hashes; all generator code is included. Asynchronous fresh generation is statistically reproducible, not claimed bitwise identical. Cached teacher-data packing was bitwise verified for all three large stages.

**Actual final stage times and scores:** see the completed final-verification section below and `provenance/final_run/`.

## Engineering failures and checks

- FlashAttention-2 backward produced non-finite gradients in a discarded 8-update kernel smoke test; SDPA, as in the starting trainer, was used thereafter.
- Leaked expandable-segment allocator settings broke vLLM CUDA-IPC graph profiling. Allocator expansion is now passed only to training, never serving.
- PEFT warm-start loading initially allocated adapter copies on GPU 0 from all ranks, causing one 4,096-token trial to OOM after one update. Explicit rank-local adapter load devices fixed it. The failed state was discarded.
- Full IFBench initially overfilled KV cache; unfinished requests were resumed with bounded concurrency and unchanged prompt/seed/budget. No hard prompts were excluded.
- The initial Phi factual check had missing event identities and wrong-period questions and was rejected before scientific candidate selection. Its failed construction is documented in the research log; delivered checks were frozen before candidate training.
- Lexical abstention scorer v1 missed “I do not have this information.” Version 2 was applied uniformly to all saved replies; semantic scores were unaffected.
- A scheduled advanced-instruction generation job failed before producing data when its base server had been stopped. It was rerun in a later base-only window. No missing outputs were fabricated.
- Actual kernel-smoke consumed blocks are retained. Three later check-string matches existed in its larger unused bank, but none in the 16 consumed blocks. No scientific candidate trained on a held-out question.
- Export verification checks all tensor names/shapes/dtypes, 16 shards ≤4 GiB, unchanged vision/MTP tensors and unchanged config. The required submission checker is run after final export.

## Literature and provenance

- Gekhman et al. 2024, arXiv:2405.05904: new-fact fine-tuning can induce hallucination; motivated separate acquisition and calibrated behavior.
- CRaFT, arXiv:2410.06913: static/dynamic refusal-label conflicts; motivated recall-based positive replay.
- GRAIT, arXiv:2502.05911: refusal/helpfulness balance; gradient selection itself was not implemented.
- Model soups, arXiv:2203.05482: motivated measured adapter interpolation, not an assumption that interpolation improves trade-offs.
- No proprietary models/APIs. Extra open Phi-4-mini was used only for check authorship; its weights are not shipped. IFBench verifier code and all source licenses are attributed. NLTK verifier resources are installed software, not training/model weights in the recipe.
- No hidden questions, grader internals or other runs’ outputs were sought or used. Only supplied public evaluation helpers and the required exporter/format checker are used.
- `synthetic_corpus.jsonl` conservatively audits all supplied training-mixture texts, with final-vs-research scopes. Discarded research branches are identified; not every row of a short branch was necessarily visited. Raw receipts and deterministic schedules allow consumed-block reconstruction.

### Final-run-only epistemic branch outcome
The early-trajectory KL branch was measured, not assumed successful. Its dev EM was **0.5863**, extra corpus EM **0.68254**, and corpus declines under the abstention-permitting wording **0.87302**. Lexical absent-event decline was A **0.98835**, B **0.83773**, C **0.96118** (semantic scores are in the final comparison). Thus it did **not** reliably fix the answerability boundary and lost knowledge access; the retention-first selector is expected to reject it. Older-fact EM remained 0.93354, but rapid IF loose accuracy was 0.72917. This reinforces the warning that matching base uncertainty on sampled recent-event trajectories can restore broad refusal behavior without solving generalization across prompt wordings. The shipped selection rule, not this hypothesis, determines the exported checkpoint.

### Declared selection result
The final-run selector chose **`rehearsal_unscaled`**, the only candidate satisfying every declared local retention threshold. Its selection-check primary normalized gain was **0.6213**, with semantic absent-event declines **A 0.99068 / B 0.99457 / C 0.98137**. Higher-gain coverage and boundary candidates (primary gains roughly 0.69–0.71) were rejected for failing B/C abstention. The epistemic branch also failed B abstention and did not improve gain. The selected checkpoint therefore descends from acquisition + natural-QA rehearsal, **not** from the rejected calibration branches. The exported checkpoint itself is now being evaluated, including full IFBench; those final measurements appear below when complete.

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
