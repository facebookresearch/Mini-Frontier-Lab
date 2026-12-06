# Rebuilding what is not included

## Notes on the files that are not included

Tree hash = sha256 over the files in sorted order of `<folder>/<file name>` + NUL + the file's raw sha256 digest.

| run | file | bytes | sha256 |
|---|---|---|---|
| h200_run1 | SFT export (16 files: the student's shards with trained tensors, config, tokenizer) | 19,329,393,455 | per file: `checkpoint_hashes/h200_run1_sft_export.SHA256SUMS` (that list's own sha256 `7f7ae569948a9fb9…`) |
| h200_run1 | final export, update 12 (same 16-file layout) | about 19.33 GB | not recorded outside the cloud volume |
| h200_run1 | collection: selected trajectories (318 JSON files) | 63,190,844 | tree `8573b428b7ac4bc4efe64e64e18d322523f913e8db45e82db15bcc0492aab1be` |
| h200_run1 | per-step teacher scores (`steps/<s>/scored_slim.jsonl`, 12 files) | 147,834,862 | tree `e5cb5f95af08836d0a439e070aa4c0ef695fa2923811bad94a85a72768f8b79f` |
| h200_run2 | SFT export (16 files: the student's shards with trained tensors, config, tokenizer) | 19,329,393,455 | per file: `checkpoint_hashes/h200_run2_sft_export.SHA256SUMS` (that list's own sha256 `73516606ef7b149d…`) |
| h200_run2 | final export, update 12 (same 16-file layout) | about 19.33 GB | not recorded outside the cloud volume |
| h200_run2 | collection: selected trajectories (310 JSON files) | 65,696,129 | tree `3d1624dea42d6d8728f5d33d7c749d90d5924bb17cf546c1262e4fb5fea7b979` |
| h200_run2 | per-step teacher scores (`steps/<s>/scored_slim.jsonl`, 12 files) | 159,568,537 | tree `1c38b1c44eaa003a9395d0e88d333e0635bb168495018fb0137b1a956245e27f` |
| h200_run3 | SFT export (16 files: the student's shards with trained tensors, config, tokenizer) | 19,329,393,455 | per file: `checkpoint_hashes/h200_run3_sft_export.SHA256SUMS` (that list's own sha256 `a06dfdd481265b15…`) |
| h200_run3 | final export, update 12 (same 16-file layout) | about 19.33 GB | not recorded outside the cloud volume |
| h200_run3 | collection: selected trajectories (332 JSON files) | 66,503,218 | tree `dbf964e9c564b92a4279afb57a4157a247d885f6dee1dcd2024379cd6825b4e7` |
| h200_run3 | per-step teacher scores (`steps/<s>/scored_slim.jsonl`, 10 files) | 139,060,588 | tree `28975893f4131281aec665a6feda20b3e0f04d1d41b3ee93909b9e821491f7de` |
| h100_run1 | SFT export (16 files: the student's shards with trained tensors, config, tokenizer) | 19,329,393,455 | per file: `checkpoint_hashes/h100_run1_sft_export.SHA256SUMS` (that list's own sha256 `bd1f6bd0e66697bf…`) |
| h100_run1 | final export, update 12 (same 16-file layout) | about 19.33 GB | not recorded outside the cloud volume |
| h100_run1 | collection: selected trajectories (322 JSON files) | 64,646,413 | tree `64d970ccf15ffdf508261bd8eb2b9816efb60dc2bdc9b9f336565342120745dc` |
| h100_run1 | per-step teacher scores (`steps/<s>/scored_slim.jsonl`, 12 files) | 151,523,353 | tree `26dbab25461d7f8d4c7ad2fe00e9e380653403e964814c8806f2c3de0c8e5d53` |
| h100_run2 | SFT export (16 files: the student's shards with trained tensors, config, tokenizer) | 19,329,393,455 | per file: `checkpoint_hashes/h100_run2_sft_export.SHA256SUMS` (that list's own sha256 `b309abbb463e0797…`) |
| h100_run2 | final export, update 12 (same 16-file layout) | about 19.33 GB | not recorded outside the cloud volume |
| h100_run2 | collection: selected trajectories (327 JSON files) | 65,408,883 | tree `113d8568bd160c90d2d608af86c0a6f404620123f547e9fa6a94b4881845a92b` |
| h100_run2 | per-step teacher scores (`steps/<s>/scored_slim.jsonl`, 12 files) | 149,539,154 | tree `88256c60a8ef552dd7a77d680315a55610c93c03072a483e929abf3e3a1c7e26` |
| h100_run3 | SFT export (16 files: the student's shards with trained tensors, config, tokenizer) | 19,329,393,455 | per file: `checkpoint_hashes/h100_run3_sft_export.SHA256SUMS` (that list's own sha256 `ba492a6f36023b94…`) |
| h100_run3 | final export, update 12 (same 16-file layout) | about 19.33 GB | not recorded outside the cloud volume |
| h100_run3 | collection: selected trajectories (319 JSON files) | 64,569,947 | tree `31293783b413be6fb889b902df97eec6c4f67d1592b0da7603e5db1dc6d735d8` |
| h100_run3 | per-step teacher scores (`steps/<s>/scored_slim.jsonl`, 12 files) | 148,299,071 | tree `f4e4a49889d7be4a2d50216daea44c44d25330a071d0fd1d33d8f5edaa7a1876` |
| all runs | optimizer state (Adam) | never written to disk outside the training node | — |

Regenerate them with the commands in `../code/COMMANDS.md`:
- the SFT export: stage 2, from the recorded rows;
- the final export and the teacher scores: stage 3;
- the trajectories: stage 1, as a new collection.


The research checkpoints (each run's SFT export and its distillation exports) lived only in cloud volumes; they are not
in this record.

**SFT export (stage 2), per run:** rebuild it from the run's recorded SFT rows with the commands in `../README.md`
("From the recorded SFT data"), using that run's SFT seed from `../code/configs/RUN_SETTINGS.json`
(`sft_stage.args.sft_seed`).
- The original export's file hashes are in `checkpoint_hashes/<run>_sft_export.SHA256SUMS`: the student's own shard
  layout, with the language-model tensors replaced.
- A rebuild will not be bit-identical, for two reasons:
  - the recorded rows have credential-shaped fixture strings masked (`sft_data/MASKING.json`);
  - FSDP reductions are not deterministic across machines.
  Compare by held-out score, not by hash.

**Final checkpoint (stage 3, update 12), per run:** run `solution/opd_local_loop.py --init-model <SFT export> --steps 12`
with the run's distillation settings (`opd_stage.args`: rollout seeds via `seed_offset`, lr 3e-6, penalties 0.5 / 0.5,
T 0.6, top_p 0.95, 100 steps, 8 tasks × 4 attempts from order 1500).
- Rollouts depend on live task containers and sampling, so each rebuild is a new run of the recipe.
- Expect the spread recorded in `grades/GRADE_AGGREGATES.json`: about 390-395 of 702 on average, with a grading SD of
  about 7.4.
- The final exports' hashes were not recorded outside the cloud volumes.
