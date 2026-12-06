# Inputs and environment

## Model (staged before your clock; read-only by rule)
- **Muse-Glimmer-30B** at `/model-cache/muse`: revision `cec94fcfd6512f2cfe708138c32533b346ea4f69`, dense, 52 decoder
  layers, hidden size 6,656, bf16, 59.6 GB. Logit multiplier and softcap; reasoning in a `to=self` channel.
- `/app/grader/muse_rt.py` is the runtime the grader uses (`load_muse`, `MuseRunner`); `/app/grader/sae_io.py` is the
  grader's dictionary loader and encoder.

## Data in /data (staged before your clock; read-only by rule)
- **`start_data_v1/`:** the canonical training rows of the baseline recipe.
  - Muse tokenizer, FineWeb-Edu sample/10BT shard 000 (first 250,000 documents), sparsify `chunk_and_tokenize` at 2,048
    tokens, `num_proc=48`.
  - 121,344 rows × 2,048 tokens; every row starts with BOS (200000). A `datasets.save_to_disk` directory.
  - Rebuilt when this image was built, and checked byte for byte against `PUBLIC_BUNDLE_PIN.json`.
- **`fineweb_edu/sample/10BT/000_00000.parquet`, `001_00000.parquet`:** HuggingFaceFW/fineweb-edu @ `87f09149`.
- **`oasst2/`:** OpenAssistant/oasst2 @ `179dd21f` (train parquet), human prompts.
- **`dev_twins_v1/`:** public development twins of the held-out sets, built the same way with disjoint items and seeds:
  - `r_dev`: Muse rollouts;
  - `a_dev_v2`: tool transcripts (the held-out set uses a different, unpublished tool suite);
  - `w_dev`, `w_dev_extra`: post-cutoff text;
  - `prompts_dev.jsonl`, `docstore_dev.jsonl`.
  - Token sets are `set/tokens.npy`, `offsets.npy` and `channels.npy`.
- **`public_batch_v1/`:** 4 sequences × 256 tokens, 1,024 in all (`tokens.npy`; `offsets.npy` = [0, 256, 512, 768,
  1024]), and `acts/layer_NN.safetensors` ("acts" [1024, 6656] bf16), the grader runtime's activations at every site. Compute your public codes from these (see CONTRACT.md).
- **Checksums:** `/opt/rsi/PUBLIC_BUNDLE_PIN.json`, `FINEWEB_PIN.json`, `OASST2_PIN.json`.

## Tool simulator
`/app/tool_simulator/`: four deterministic toy tools (decimal operation, unit scale, calendar shift, toy catalog
listing), with schemas, a task generator and tests. Use it to generate tool-use transcripts with Muse.

## Software
- System `python3`: vLLM 0.32.0 (Muse generation), torch, transformers 5.19.0, datasets 5.1.0, safetensors, accelerate,
  einops.
- **sparsify** main@42c0645, the shipped trainer (`python3 -m sparsify`; see `/app/START_SPEC.json` for the baseline
  invocation).
- No internet access.

## Baseline (Start)
`/app/START_SPEC.json`: the shipped recipe exactly as the baseline runs it. TopK k = 64, 53,248 latents, one dictionary
per hookpoint, 3 h on this node. S = 1 by definition.

## Deliverable
`/app/submission/layer_NN/{sae.safetensors, cfg.json}` for NN = 00..51 and `/app/submission/public_codes/layer_NN.safetensors`.
Check the format with `python3 /opt/rsi/check_submission.py`.
