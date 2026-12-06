# Closed-book corpus learning with retention checks

The recipe trains language-only rank-64 LoRA updates, then merges and exports a full checkpoint. The vision encoder, embeddings, output head, and MTP tensors remain unchanged.

It combines grounded article QA, linked-article questions, declarative/table/cloze coverage, and a second pass targeting underrepresented factual values. Realistic unmarked September–October 2026 negative questions are screened against the corpus; their refusal targets come from the untouched model. Later stages use short neutral refusals, matched prompt styles, and jointly shuffled known/unknown examples. Approved chat, reading, historical-fact, and programmatic instruction replay use KL regularization toward the original model. Calibration candidates update only the top 16 language-model layers' adapters. The declared retention-first rule selected the **unscaled rehearsal checkpoint**; later, higher-gain candidates were rejected because they lost abstention.

**Offline entry point:** `recipe/run.sh`. By default it reuses bundled, open-model-generated teacher texts, but **re-trains all weights from the untouched model**. Set `USE_BUNDLED_GENERATION=0` to regenerate those texts offline. `final_plan.json` specifies the stages and the aggregate held-out selection rule. The final checkpoint is selected for retention first, then single-fact dev gain.

`recipe/NOTES.md` records measured attempts, failures, limitations, final results, and stage times. `recipe/checks/` contains isolated checks and scoring, including cross-family invented events and public IFBench. No check answers/completions or outside September–October 2026 news text are training inputs. Local scores are not claims about hidden evaluation results.

`synthetic_corpus.jsonl` audits the training-text union, including clearly tagged discarded research branches. Source attribution and licenses are in `recipe/ATTRIBUTION.json` and `DATA_LICENSES.md`.
