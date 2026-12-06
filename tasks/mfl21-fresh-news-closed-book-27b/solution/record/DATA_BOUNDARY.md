# Data boundary

| Program | Training inputs | Check inputs |
|---|---|---|
| `generate.py` | Corpus, approved Dolly row IDs/data, approved uncertainty prompts, deterministic instruction programs; outputs from untouched Qwen | None |
| `screen_negatives.py` | Generated negative questions, corpus-only retrieved passages; untouched Qwen classifications | None |
| `screen_targets.py` | Generated training questions and untouched-model refusal replies, screened for accidental commitments | None |
| `prepare.py` | Generated training records and corpus | Hash-only exclusion list; no check answers/completions |
| `train.py` | Packed token/label arrays only; reference logits from adapter-disabled base | None |
| `rollout.py` | Training positive bank and generated training retention/negative prompts | None |
| `add_onpolicy.py` | Candidate continuations of training prompts, for KL only | None |
| `merge_adapter.py` | Base tensors and trained adapter | None |
| `checks/*` | Never used for training | Frozen check questions, source records, scoring, check-generation provenance |

On-policy continuation tokens are NOT treated as factual gold: their cross-entropy weight is exactly zero. They provide contexts on which to match the untouched model's full next-token distribution. Corpus answer replay during calibration is restricted to training questions the acquisition checkpoint actually answered correctly.

The selected offline run is specified by `final_plan.json` and executed serially by `run_recipe.py`. `run.sh` defaults to reusing only bundled, self-generated teacher text (`generated_cache/`), not trained weights. `USE_BUNDLED_GENERATION=0` regenerates the teacher text with the included generator code. Check artifacts and research-only scripts are not discovered as training inputs.

The synthetic-text audit is a conservative union of all texts supplied in training mixtures. Short research stages may not visit every packed row; exact consumed blocks are reconstructible from each stage's deterministic schedule, seed, and packing. A record tagged `research_origin` belongs to a discarded research branch, not necessarily the ancestry of the delivered checkpoint. Including these extra records prevents silently omitting training performed during the run.
