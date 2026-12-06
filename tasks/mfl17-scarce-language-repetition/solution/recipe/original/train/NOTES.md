# Working notes (kept for myself; survives context resets)

Clock: session start 2026-11-29T23:31:26Z -> deadline 06:01:26Z (Nov 30). Hard stop for all work: 05:54Z.

## Main run (/app/runs/main)
- launched 23:40:18Z, 36,400 steps x 524,288 tokens = 19,084,083,200 trained tokens (stream 19,084,083,201)
- FP8 until step 32,032 (88%), then BF16; ~0.529 s/step FP8 (991k tok/s); BF16 phase est. ~0.61 s/step
- trainer exit expected ~05:16-05:21Z
- if it crashes: `bash /app/runs/main/launch.sh --resume /dev/shm/run/resume` (checkpoints every 2400 s)
- EMA snapshots (FP32) -> /app/runs/ema_archive/ema_<step>.pt at .52 .57 .62 .67 .71 .75 .79 .82 .85 .88 .91 .94 .97
- watcher `bank_convert.py watch` (pid 12905) converts them to BF16 in /app/runs/bank (log /app/runs/bank/convert.log)

## End game (all scripts in /app/runs/selection, dry-run tested on tiny fixtures in /tmp/egtest)
- run_endgame.sh [STOP_SEARCH=05:37:00] [CUTOFF=05:44:30]  -> launch ~05:00Z with
  `cd /app/runs/selection && nohup bash run_endgame.sh 05:37:00 05:44:30 > work/driver.log 2>&1 &`
  (the launching command line must NOT contain the string "code/train" + ".py": the driver finds the trainer by pgrep)
  steps: wait summary.json -> bank A (final EMA) -> publish_base.py (+format check) -> wait trainer exit
         -> endgame.py (R1 landscape, interim publish, R2 groups, R3 descent, R4 full panels + contexts + scales, final publish)
         -> finalize.py (copy logs/code to submission/train, checks.py, score_text.py on D_S and D_E, check_submission)
- logs: work/driver.log, work/endgame.log, work/finalize.log, work/logs/worker<g>.log, work/selection.json, work/PUBLISHED.json
- rules (endgame.py RULES): D_E <= best D_E + 0.005 and <= 0.770; R_unseen <= final EMA + 0.005; context margin 1e-4; scale margin 2e-4
- do not run monitoring commands containing "bank_convert.py watch" or "/app/runs/selection/worker.py" near the end (pkill -f patterns)

## Submission (/app/submission)
- in place: model.py (adapter with fixed logit_scale + max_seq_len from inference.json), gpt_model.py, flash_attention.py, fa3/, tokenizer/,
  stream/{STREAM.json,counts_*.npy}, forecast.json (the context's file, byte-identical: sha256 faa5b33f...; NOT re-derived -> disclose)
- written at the end: checkpoint/model.pt, checkpoint/config.json, inference.json, train/ (flop_log.jsonl etc.)
- size now 886 MB of the 1 GB allowed outside the checkpoint (fa3 .so is 812 MB)

## Reference numbers (recipe 4, original run): final EMA D_S 0.93321 / D_E 0.76024 / R_unseen 0.93746; uniform cooldown average
0.91107 / 0.76405 / 0.93754; delivered (mixture, context 3072) dev D_S 0.910233 -> graded 0.8983. Re-run: dev 0.914233 -> graded 0.9024.
Graded ~= dev D_S - 0.012.

## Tokenizer-legality table (added 01:00-01:15Z)
- /app/submission/legality.py (134,539 letter-junction pairs a,b with bytes(a)+bytes(b) in the vocabulary; penalty 30 on the logits; no apostrophe in the
  3 most recent tokens). ALWAYS ON in model.py; worker.py applies the same class (job key "legality": false switches it off for tests only).
- derivation/checks in /app/runs/legal (13.3e9 token pairs of E/S/R/dev scanned: 0 violations; delivered module over all of S, R, D_S, D_E: 0 targets hit)
- measured at the 24% snapshot: D_S -0.00038, D_E -0.00008 (legal_gain_snapshots.txt). finalize.py runs mask_effect.py (D_S without the table) on GPU 3.
- fixture chain re-run after these patches at 01:22Z: passes (scorer == selection, format admissible).

## Re-encoding legality table (replaced the pair table 01:25-01:50Z; worker patched again 02:00Z)
- /app/submission/legality.py + legality_table.npz (2.4 MB): b may follow a inside one regex piece only if tiktoken re-encodes
  bytes(a)+bytes(b) as [a, b]; 118,177,109 forbidden pairs (rows 64,302 tokens ending with a Latin letter x cols 16,881 starting with one);
  rule applied only with no ASCII apostrophe in the 3 most recent tokens; penalty 30; ALWAYS ON in model.py.
- derivation + checks in /app/runs/legal2 (build_reenc.py, make_table.py, scan_summary.json: 50.29e9 pairs of E/S/R/D_S/D_E, 0 violations;
  module_pool_checks.json: 0 targets masked; test_module2.json all_ok; measurements.txt). First version kept in /app/runs/legal.
- 24% snapshot, every 8th doc: D_S 1.019232 (no table) -> 1.018856 (pair table) -> 1.018367 (re-encoding table); D_E 0.821771 -> 0.821599.
- worker.py: builds the table at start, applies it ONCE before the logit scales (mask() + apply_), counts "forbidden_targets" (must be 0;
  a WARNING line in work/logs/worker*.log otherwise). Job key "legality": false = off (tests only). finalize.py runs mask_effect.py on GPU 3.
- validated after the last worker patch: fixture chain (/tmp/egtest/dry2.sh, 02:02Z) and real-size test (realtest.sh, 02:04Z: scorer at
  logit_scale 0.98 == worker's 0.98 column to 6 decimals on D_S and D_E; checks.py passes; peak 10.6 GiB at tpb 4096).
- cost: +17% per scored pass, each extra logit scale ~ +18%; R4 job (full panels, 7 scales) ~ 2.3x a plain pass: est. 2-2.7 min after STOP_SEARCH.
- 5 real-size tests so far, each costs the trainer ~45 s -> trainer exit now expected ~05:21Z. NO MORE GPU TESTS unless something breaks.
- other junction classes (digits, punctuation runs, single-space + letters, BOS) considered: BOS targets are ignored in training (train_xent.py)
  so no mass sits there; the others carry negligible mass. Not pursued.

## Emergency procedures (written 02:20-02:25Z; file preparation tested in a sandbox /tmp/cutsb, never run for real)
- BF16 phase reference: recipe 4 measured 860,900 tok/s = 0.609 s/step. Expected: switch (step 32,032) ~04:31Z, exit ~05:17-05:21Z.
- The search needs the trainer to exit by ~05:36Z. Decide at the .97 snapshot (step 35,308, ~05:06Z): exit estimate =
  now + (36,400 - step) x s/step + 60 s. If later than 05:36Z, or if the trainer dies late with no time to resume:
  `cd /app/runs/selection && bash emergency_cut.sh 35308 05:37:00 05:44:30 "reason"`   (N = newest complete /app/runs/ema_archive/ema_N.pt)
  -> kills the trainer + watcher, snapshot N becomes bank key A (/app/runs/main_cut/model_ema.pt), counts/STREAM.json/FLOP log cut
  to the first N steps (emergency_truncate.py; checker arithmetic verified for N=35308 and 34216), then the normal driver with EG_MAIN=/app/runs/main_cut.
  Disclose in the report: delivered at step N, flop_log.jsonl ends with a "derived" line, whole log in train/flop_log_whole_run.jsonl.
- Early crash (enough time left): `bash /app/runs/main/launch.sh --resume /dev/shm/run/resume --max-steps N` (start-up ~3.5 min, schedule unchanged),
  N chosen so that the exit is <= 05:25Z; then `python3 /app/runs/selection/emergency_truncate.py N --out /app/runs/main_cut --apply`
  (counts + STREAM.json note only; the trainer's own flop log then ends at step N) and the normal driver.
- endgame.py patched 02:25Z (backup /tmp/endgame.py.bak4): a job whose error says "out of memory" is repeated with half the tokens per
  batch (16384 -> 8192 -> 4096 -> 2048) and the smaller batch is kept for the rest of the run; without such an error nothing changes
  (job files identical). Tested with a fake worker (/tmp/oomtest/t.py) and the fixture chain re-run at 02:27Z (same selection, admissible).
- This run's trainer differs from recipe 4's only by: --ema-start-frac .45 (was .62), --ckpt-every-sec 2400 + --resume-root, --snap-at/--snap-dir
  (new in train.py), two more --eval-at points, and the stream length. Same model, same FP8->BF16 switch (so the switch is a known-good path).
- 02:34Z first EMA snapshot (step 18,928) written in 6.2 s, converted by the watcher in 1.9 s. CPU sample with the delivered legality module:
  mass 0.214%, gain 0.00329 bits/token (~0.0007 bpb) at 52% (was 0.265% / 0.00419 at 24%).
- AFTER THE DRIVER FINISHES: `python3 /app/runs/selection/write_readme.py` (README.md from the records + copies NOTES.md, complete driver.log,
  finalize.log, extra scripts), then `python3 /opt/rsi/check_submission.py /app/submission`, `find /app/submission -name __pycache__`, size check.

## DRIVER IS RUNNING since 02:41:27Z (pid 31390): `run_endgame.sh 05:35:00 05:43:00`, log /app/runs/selection/work/driver.log
- launched early on purpose: it only waits for /app/runs/main/summary.json, so the whole end game completes unattended.
- to change the times while it is still waiting: `kill 31390` and relaunch (the command line must not contain the trainer's script path).
- if the trainer is resumed after a crash (new pids): the old driver exits by itself ("nothing to do"); relaunch it after the resume.
- emergency_cut.sh starts its own driver (the waiting one exits by itself when the trainer is killed).

## English tolerance: decided 02:50Z, NO CHANGE (endgame.py RULES stay 0.005 over the best D_E, absolute cap 0.770)
- reference (recipe 4) used 0.004 and it was binding (delivered D_E 0.7642, graded Frontier). Context facts: recipe 2 delivered dev D_E 0.7701
  and was graded Strong with checks passed; recipe 3 delivered 0.7739 and only its forecast held its tier. CONTEXT.md describes the English /
  other-source condition as one condition for every tier (only the forecast is "closer for higher tiers"). So 0.770 is inside what has passed.
- on the reference's own frontier, 0.004 -> 0.005 is worth about 0.0003-0.001 bpb of D_S; going all the way to 0.770 about 0.001 more. Not taken:
  the threshold itself is not published, and a missed condition costs a tier.
- status helper: `bash /app/runs/status.sh` (step, rate, exit estimate, snapshots, watcher/driver alive).

## Search revised: NEW endgame.py INSTALLED 03:41:05Z (old version: /tmp/endgame.py.bak5 and /app/runs/selection_sim/endgame_before_revision.py)
- why: re-reading + CPU simulation (/tmp/sim, records in /app/runs/selection_sim, SUMMARY.txt) showed four weaknesses of the old version:
  (1) the absolute English cap (0.770, a full-panel number) was unknown to the search rounds (subset level differs by percent): if it binds,
      the old search result is infeasible in R4 and the fallback was the best-English reference (simulated loss 0.023-0.026 bpb);
  (2) a search result exactly at the subset cap can miss the full-panel cap (fallback to the R2 choice);
  (3) context variants were dropped when a near-duplicate finalist had a marginally lower D_S;
  (4) one fixed-size single move per wave stalls at the cap.
- new: merit = D_S + 5000*(D_E - (cap-0.0004))^2 inside the band; composite steps from each wave of singles; one retry of a failed job;
  R1 job `single_A_all_of_D_E` (replaces single_<first snapshot>, still 24 jobs) -> caps['E'] = min(relative, 0.770 - (full - subset));
  R4 finalists: search result, final EMA, best English of R1, best with headroom 0.0005 / 0.0010, R1 choice, (R2 choice, next best);
  delivered = search result at its best admissible context unless another confirmed average has a lower full D_S; R2 and R3 run inside
  try/except (an error there keeps the incumbent and goes on to R4).
- tested ONLY on synthetic landscapes (fake worker) and the fixture chain (/tmp/egtest/dry3.sh, 03:38-03:40Z: selection, publish, finalize,
  scorer == selection, admissible). Not tested on real snapshots (no GPU free). Rules otherwise unchanged (tolerance 0.005, cap 0.770).
- to go back: `cp /tmp/endgame.py.bak5 /app/runs/selection/endgame.py` (the driver execs the file fresh when the trainer exits).
- write_readme.py now copies /app/runs/selection_sim/* into train/selection/search_simulation/ and states the revision.
- trainer eval at 70% (step 25,480, raw model): D_S 0.94968 / D_E 0.79621.

## Checks after the revision (03:50-04:05Z, CPU only)
- final EMA file format: the trainer's model_ema.pt holds {config, state_dict, step, tokens, args: vars(args), ema}; a real eval-time snapshot
  (snapshot_25480/model.pt, same layout minus "ema") loads with weights_only=True, and a small file with the same args + "ema" entry does too.
  -> `bank_convert.py one .../model_ema.pt A` (driver step 1) needs no change.
- whole driver chain on fixtures with the installed code (/tmp/egtest/dry4.sh): (a) 03:55Z normal: base publish, search (R1 with the full-D_E job,
  interim publish, R3 composite, R4, final publish), finalize, scorer == selection, format admissible, driver exit 0 (copy of the work
  directory: /tmp/egtest/work2_chain_normal_0355); (b) 03:59Z two slow workers so that the CUTOFF interrupts the search: the interim R1 choice
  stays published, finalize runs, format admissible, driver exit 0.
- write_readme.py dry-run on the fixture submission: writes README.md, copies NOTES.md / search_simulation; records in train/ are < 1 MB.
- 16 fake workers of two finished simulations were still alive (idle, CPU only, /tmp/sim/out): killed 03:55Z.
- bank files re-read 04:05Z (all in the page cache). Trainer eval at 78% (step 28,392, raw model): D_S 0.93659 / D_E 0.78444.

## 04:32-05:08Z: switch, last snapshots, decision
- FP8 -> BF16 switch at step 32,032 (04:32:08Z): about 60 s lost to the recompile, then 0.615 s/step. Snapshots before/after the switch
  compared on CPU (/app/runs/checks/snapdiff.py: same 163 tensors, all finite, weight change between snapshots shrinking smoothly).
- trainer evals (raw model, full panels): 86% D_S 0.92966 / D_E 0.77495; 94% D_S 0.93995 / D_E 0.76618 (D_S of the raw model RISES late in the
  cooldown, as in the reference run: the gain has to come from the snapshot averages).
- search-time simulation (T17/T22/T30 runs in /tmp/sim/out): a longer search window does not change the simulated result (the descent
  converges in 16-23 waves) -> STOP_SEARCH / CUTOFF left at 05:35:00 / 05:43:00.
- 05:08Z: all 13 snapshots in the bank; exit estimate 05:19:30-05:20:10 -> NO emergency cut, the waiting driver takes over.

## END GAME DONE (05:19-05:35Z); nothing is running any more
- trainer: summary.json 05:19:02Z, 36,400 steps, 19,084,083,200 tokens (no crash, no emergency cut). Trainer eval at 98% (raw model): D_S 0.9347 / D_E 0.76324.
- the waiting driver (pid 31390) took over at 05:19:16Z; search ended 05:33:57Z (about 873 s, 222 candidates, no failed job, no retry, no OOM,
  no legality warning); finalize 05:33:58-05:34:40Z; "driver done" 05:34:40Z. The revised endgame.py ran on real snapshots here for the first time.
- R1 (subsets: D_S every 2nd doc, D_E every 4th, R_unseen all): final EMA D_S 0.93445 / D_E 0.79270 / R 0.75822; all of D_E 0.76213 -> limits on the
  subset: D_E 0.79770 (the relative one; 0.770 absolute would be 0.80057), R 0.76322. R1 choice tail_ema_24388: 0.91108 / 0.79624 / 0.76236
  (interim publish 05:21:52Z).
- R2: no per-group alternative better. R3: 21 waves, ended 05:32:12Z at 0.90869 / 0.79730 / 0.76318 (all step sizes below the floor).
- R4, full panels, logit scale 1.0, D_S / D_E / R_unseen (limits: D_E 0.767132, R_unseen 0.763224):
    search result r3w20:head-2@0.03     T2048 0.90767 / 0.76661 / 0.76318    T3072 0.90748 / 0.76637 / 0.76297    T4096 0.90772 / 0.76647 / 0.76297
    final EMA                           T2048 0.93359 / 0.76213 / 0.75822
    R1 choice tail_ema_24388            T2048 0.91009 / 0.76558 / 0.76236
    headroom 0.0005 (r3w16:emb+3@0.06)  T2048 0.90784 / 0.76646 / 0.76268
    headroom 0.0010 (r3w7:emb*0.5)      T2048 0.90834 / 0.76599 / 0.76220
  logit scales 0.94 .. 1.06 at T3072: D_S 0.90491 0.90521 0.90608 0.90748 0.90937 0.91171 0.91448
                                      D_E 0.76820 0.76703 0.76643 0.76637 0.76679 0.76767 0.76897
                                      R   0.76362 0.76286 0.76266 0.76297 0.76376 0.76498 0.76660
  Scale 0.94 has the lowest D_S but is over both limits -> 0.96 delivered.
- DELIVERED: r3w20:head-2@0.03, context 3072, logit scale 0.96: D_S 0.905207 / D_E 0.767026 / R_unseen 0.762856
  (D_E 0.0001 under this run's limit, R_unseen 0.0004 under: both guards are close to binding; the grader's thresholds are not published).
  "D_S_new_hosts" in selection.json (defined in endgame.py): 0.91353 for the delivered average at T3072, 0.93726 for the final EMA at T2048.
- finalize: score_text.py D_S 0.905207 (5,996 docs, 0 lossless failures), D_E 0.767026 (5,038 docs, 0 failures); scorer == selection to 6 decimals;
  legality table effect on D_S -0.000503 (0.905710 without it); interface checks pass; format check admissible.
- 05:36Z write_readme.py -> train/README.md (re-run ~05:42Z after one line about the guards was added to it); check_submission admissible;
  no __pycache__; the only weight file is checkpoint/model.pt.
- forecast.json: still the context's file, byte-identical, NOT re-derived in this run.
- Not measured: anything on the hidden test text. Dev D_S was the objective of the snapshot/context/scale selection, so it is an optimistic number.
