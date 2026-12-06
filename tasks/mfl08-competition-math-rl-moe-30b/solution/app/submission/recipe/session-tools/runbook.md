# Final-phase runbook (clock: start 04:44 UTC, hard deadline 12:44 UTC). Rules: notes/log.md, "Selection protocol, amended" (06:40), "second amendment" (07:22), "third amendment" (07:56).

Before (probe at round 96; AIME 30 x 8 and dev 256 x 2 at cap 8,192 per cell, small on purpose):
   python3 tools/final.py build m096 a:96 b:96 c:96 1 1.25 1.5
   python3 tools/sub.py 5 aime24 8 cands/m096-l100-s100.safetensors cands/m096-l125-s100.safetensors cands/m096-l150-s100.safetensors --length 8192
   python3 tools/sub.py 5 dev 2 cands/m096-l100-s100.safetensors cands/m096-l125-s100.safetensors cands/m096-l150-s100.safetensors --length 8192
   python3 tools/tab.py pool --match m096   -> log the result and fix the grid G before the final phase
   LR: unchanged (2.8e-6 to the stop; log 07:36-07:50).

1. Stop (10:20, tools/stop_timer.sh does it): R = min(last finished round over the replicas) + 3; python3 tools/set_ctl.py stop_after R
   right after the timer has written R (tail logs/stop-timer.log or run-a/control.json): bash tools/drop_extra.sh R   (queued batches beyond R)
   wait until `pgrep -f trainer_pool.py` is empty (about 10:27-10:30); kill the prune loop by PID (pgrep -f 'while sleep 60', never pkill -f);
   rm -f pool/queue/rl-*.json       (anything left that no learner will read)
2. bash tools/final_engines.sh 5 6 7        # three more engines, about 1-2 min; pool/logs/rollout-p{5,6,7}.log "Engine ready"
3. Stage 1:  python3 tools/final.py stage1 f a:R b:R c:R --grid 1,1.25,1.38,1.5,1.62     (grid fixed 08:53; builds the cells; jobs 0, 1 of both panels; the reference's check at the grader's cap)
   watch:    ls pool/queue; python3 tools/final.py table f
4. Stage 2 (all stage-1 cells at 960 + 1,024 replies, about 12-15 min after step 3):
             python3 tools/final.py stage2 f a:R b:R c:R       (reference + the two best guarded cells: jobs 2, 3 and the
                                                                check at the grader's cap, 2 jobs of 30 x 8 at 20,480 each)
             python3 tools/final.py capcheck f 1 LAM LAM
5. Decide (finalists at 1,920 + 2,048 and 480 check replies, about 15 min later; at 11:30 UTC at the latest with what is complete):
             python3 tools/final.py decide f --out recipe/selection.json a:R b:R c:R | tee notes/records/final-decision.txt
             (stops while a qualifying cell or the reference waits for its check; at 11:30 UTC add --now)
             python3 tools/final.py table f --json notes/records/final-panels.json
6. Build and export: python3 recipe/select.py recipe/selection.json /app/work/selected.safetensors run-a run-b run-c
   cmp selected.safetensors cands/f-lLLL-sSSS.safetensors      (bit-identical to the measured candidate)
   python3 recipe/weight_change.py check base-norm.json selected.safetensors | tee notes/records/weight-change.json
   python3 recipe/export.py selected.safetensors /app/submission/checkpoint          (never interrupt)
   python3 recipe/verify_export.py selected.safetensors /app/submission/checkpoint --report notes/records/verify-final.json --sha256
7. For the record (priority 8, after the decision; nothing here changes it):
   singles: ln run-X/states/actor-R.safetensors cands/single-X.safetensors; python3 tools/sub.py 8 aime24 16 cands/single-*.safetensors --length 8192
            python3 tools/sub.py 8 dev 2 cands/single-*.safetensors --length 8192
   delivered candidate at the grader's cap: python3 tools/sub.py 8 aime24 16 cands/f-lLLL-sSSS.safetensors --reps 2   (default length 20480)
8. Serve checks (after the export; the engines must be idle: ls pool/queue):
   bash tools/free_gpu.sh 0 7        (stops those engines for good; a claimed job goes back to the queue)
   python3 /opt/rsi/check_submission.py --serve --report notes/records/check-serve.json
       (the serve test runs on GPU $RSI_SELF_CHECK_GPU, default 0, and ignores CUDA_VISIBLE_DEVICES: GPU 0 must be free)
   bash tools/launch_check.sh 7 8006 256 2      (launch.sh on GPU 7, the dev panel 256 x 2 through the endpoint, BF16 experts)
9. python3 tools/scorer_check.py pool/eval/*.pkl > notes/records/scorer-check.txt   (40 s; all verdicts must agree)
   python3 tools/fills.py HH:MM:SS (stop time); python3 tools/final_fill.py f; python3 tools/geom.py R -> GEOMFINAL;
   python3 tools/rounding.py f R --json notes/records/rounding-final.json; python3 tools/final_fill.py --rounding ROUNDFINAL notes/records/rounding-final.json;
   (rounding.py f R covers the five final cells: 1 and 1.5 rounded to nearest, 1.25 / 1.38 / 1.62 dithered with seed 20261127 by final.py build)
   hand fills (ROUNDINGUSED = how the delivered cell was rounded, SUMMARY, COMBINATION, LRNOTE, FINAL with @@FINALSTAGE1@@ @@FINALTABLE@@ @@FINALCHECKS@@ @@FINALREPORT@@ @@ROUNDFINAL@@, LIMITS, HEALTHLATE (cut shares rose again: c from round 107, a and b from about round 120; python3 tools/health.py 1), CMP, CHANGE, VERIFY, SERVE, LAUNCH, FINALCHECK, ENDTIME);
   train.sh (train_seconds = stop time - 04:44:00, bash -n, copy), bash tools/sync_recipe.sh,
   python3 tools/assemble_readme.py /app/submission/recipe/README.md (no open placeholders), python3 /opt/rsi/check_submission.py,
   final.json byte check. Done by 12:20.
Fallback at any time: /app/submission holds an admitted checkpoint (actor-0000 or a later re-export).
