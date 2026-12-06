# What is in this submission

Written by `selection/write_readme.py` from the records in this directory; every number below is read from `RESULTS.json`, `selection/selection.json`, `summary.json`, `../stream/STREAM.json` or `../inference.json`.

## The model

- Decoder-only transformer trained from random initialisation by `code/train.py` (launch line: `launch.sh`): 22 layers, width 1536, 12 heads, vocabulary 65536, training context 2048; 1460339550 parameters, stored as bfloat16 in `../checkpoint/model.pt`.
- Trained tokens: 19084083200 (last line of `flop_log.jsonl`; the trainer logs every 20th step and the last one); the stream describes 19084083201. Steps: 36400 of 36400 planned.
- Stream (`design/design.py`, `build_stream.py`, `../stream/STREAM.json`): 3 phases, E 17,158,398,065 tokens (89.91%), S 1,296,444,320 tokens (6.79%), R 629,240,816 tokens (3.30%). English documents are used at most once and never from `E_excluded.npy`; S and R documents repeat with whole-document counts.

## How the delivered weights were chosen (`selection/`)

- The trainer saved EMA snapshots through the learning-rate cooldown. `selection/endgame.py` compared fixed convex combinations of those snapshots (whole-model and per parameter group) by bits per byte on the dev panel D_S, with guards on D_E and on R documents the stream never trained on (`selection/R_unseen`). Nothing was fitted by gradient to dev text; the rules (`rules` in `selection/selection.json`) were fixed before the run ended.
- The search code was revised once during the run (installed 03:41 UTC, while the trainer was still running and before the search had scored any snapshot). The revision: candidates are compared by D_S plus a smooth charge inside the last 0.0004 bpb below the English cap; each wave of single regional moves also proposes composite steps; a failed job is repeated once; one extra job (the final EMA on all of D_E) translates the absolute English cap to the search subset; the confirmation round also scores two fallback candidates with English headroom and delivers the search result at its best admissible context. **This revision was tested only on synthetic landscapes with a fake worker (`selection/search_simulation/`, see `SUMMARY.txt` there) and on tiny fixture models, not on real snapshots**; the version before it is `selection/search_simulation/endgame_before_revision.py`.
- Selected: `r3w20:head-2@0.03` (search result at context 3072).
- Snapshot weights: `{"ema_24388": 0.0596, "ema_25844": 0.1338, "ema_27300": 0.1338, "ema_28756": 0.1338, "ema_29848": 0.1338, "ema_30940": 0.0858, "ema_32032": 0.0858, "ema_33124": 0.0858, "ema_34216": 0.0493, "ema_35308": 0.0493, "A": 0.0493}`; per-group weights: `{"emb": {"ema_18928": 0.0332, "ema_20748": 0.0332, "ema_22568": 0.0332, "ema_24388": 0.1214, "ema_25844": 0.0304, "ema_27300": 0.0304, "ema_28756": 0.0304, "ema_29848": 0.0304, "ema_30940": 0.05, "ema_32032": 0.05, "ema_33124": 0.05, "ema_34216": 0.1692, "ema_35308": 0.1692, "A": 0.1692}, "head": {"ema_24388": 0.0653, "ema_25844": 0.1474, "ema_27300": 0.1474, "ema_28756": 0.1474, "ema_29848": 0.1474, "ema_30940": 0.055, "ema_32032": 0.055, "ema_33124": 0.055, "ema_34216": 0.06, "ema_35308": 0.06, "A": 0.06}}`.
- Selection panels (the worker's scores): selected D_S 0.905207 / D_E 0.767026 / R_unseen 0.762856; the final EMA alone D_S 0.933594 / D_E 0.762132 / R_unseen 0.758224.
- **Both guards ended close to this run's own limits**: delivered D_E 0.767026 against a limit of 0.767132 (the final EMA's D_E + 0.005), R_unseen 0.762856 against 0.763224. The logit scale 0.96 lowers D_S from 0.907479 to 0.905207 and raises D_E from 0.766366 to 0.767026. The thresholds the grader applies to English and to Basque from other sources are not published; these limits are this run's own choice, so it is not confirmed that they are tight enough.
- Scoring settings in `../inference.json`: context 3072 tokens, fixed logit scale 0.96 (both compared on D_S among a few fixed values, see `selection.json`).

## The tokenizer-legality table (`../legality.py`, `../legality_table.npz`)

- `model.py` subtracts a fixed penalty from the logits of next tokens that the tokenizer can never emit after the current token: inside one piece of the tokenizer's split pattern, token b can follow token a only if the tokenizer encodes bytes(a)+bytes(b) as [a, b]. The table is derived from the vocabulary alone (`selection/legality/build_reenc.py`, `make_table.py`), it is read at the input tokens only, and it is identical for every document.
- Checks: `selection/legality/scan_summary.json` (token pairs of E, S, R, D_S, D_E scanned for violations of the rule; this scan read the token files of all of E, including documents excluded from training, for verification only: nothing was fitted or derived from it) and `selection/legality/module_pool_checks.json` (targets the delivered module would exclude).
- Effect on the delivered checkpoint, measured with the task's scorer on D_S: 0.905710 without the table, 0.905207 with it (-0.000503).

## Measured results (`RESULTS.json`)

- `/app/workspace/score_text.py` on dev D_S: **0.905207** bits per byte (5996 documents, 4001440 tokens scored, lossless failures 0).
- `/app/workspace/score_text.py` on dev D_E: **0.767026** bits per byte (5038 documents, 3995951 tokens scored, lossless failures 0).
- Interface checks (`selection/checks.py`): `{"parameters": 1460339550, "max_seq_len": 3072, "logit_scale": 0.96, "dtype": "bfloat16", "tokenizer_round_trip_and_pinned_ids_docs": 80, "full_context_forward": 3072, "max_unchanged_prefix_logit_difference": 0.0, "max_repeat_logit_difference_after_other_input": 0.0, "empty_and_single_token_shapes": true, "fa3": true}`.
- Format check: `{"admissible": true, "problems": [], "checkpoint_bytes": 2920731956, "other_bytes": 890117731, "described_tokens": 19084083201, "trained_tokens": 19084083200, "stream_tokens_checked": true}`.
- These are dev-set numbers; D_S was also the objective of the snapshot selection, so the number on new text can differ.

## The forecast (`../forecast.json`)

- **Not re-derived in this run.** The file is byte-identical to `/app/context/recipes/4-current-solution/recipe/forecast.json` (sha256 `faa5b33fc74d566ac705ae12f52ea27859b01133fbe3b1a8234d4a66cc15cd81`), the forecast of the earlier solution in `/app/context`. No experiment of this run tested or changed it.

## Other things a reader should know

- While the trainer ran, a few single-GPU and CPU tests of the selection code shared the node with it (see `NOTES.md`); they used only snapshots of this run and the dev panels.
- Dev panels D_S and D_E were used to choose among fixed snapshot averages, context lengths and logit scales, and to measure the legality table; they are separate files from the training pools.
- The R_unseen panel is 1164 R documents; their largest count in `../stream/counts_R.npy` is 0 (0 = none of them was trained on).

## Files

- `code/`, `launch.sh`, `train_log.jsonl`, `flop_log.jsonl`, `summary.json`, `UNTRAINED_TAIL.json`: the trainer and its logs
- `design/`, `build_stream.py`: how the stream was built
- `selection/`: snapshot bank, search, publication and assembly scripts with their logs; `RESULTS.json`: final measurements
- `selection/legality/`: derivation and checks of the tokenizer-legality table (`measurements.txt`: what it gains)
- `NOTES.md`: working notes kept during the run (times in UTC)
