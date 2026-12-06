cat > /work/forge/copycode.sh <<'EOF'
#!/bin/sh
# copy the pipeline code (no generated tasks or data) into the research folder
D=/var/log/rsi/research/code
mkdir -p $D/effsrc $D/img/press
cd /work/forge
cp -f *.py *.prompt press_prompt psruntime.frag areas.txt copycode.sh $D/ 2>/dev/null
cp -f effsrc/*.py $D/effsrc/
cp -f img/press/Dockerfile $D/img/press/
cat > $D/README.md <<'EOT'
# Round 2 pipeline (code only; no generated tasks or data)

Working directory during the run: /work/forge. Order of use:

1. `briefs.py`, `psbriefs.py`, `areas.txt` - DeepSeek writes one-line briefs per domain area (sed) / layout area (PostScript).
2. `sedlane.py` - per brief: DeepSeek writes a policy in the tape DSL (`sed.prompt`); `sedcompile.py` (recipe 6) compiles it
   to a Python model (`rewrite(text)`), a GNU sed script (the reference solution) and a fixture generator; `tape_capture.py`
   compares sed and model on three fixture seeds inside the task image; then the folder is packaged (`common.py`
   templates, `tapecheck.py` runner shipped with the tests). `SEDIO` in this file is the sed I/O contract.
3. `pslane.py` - same for PostScript: DeepSeek writes `evaluate(job)` in a Python subset (`presspython.prompt`,
   `ir.prompt`), `irext.py`/`ircompiler.py`/`psbackend.py`/`psruntime.frag` (recipe 6) compile it to a PostScript
   `layoutJob`, `press_capture.py` compares Ghostscript and model, `presscheck.py` is the shipped checker.
   `img/press/Dockerfile` is the image used for capture and for `jobprofile.py`. `PSIO` is the PostScript I/O contract.
4. `effsrc/effprobe.py`, `effrun.py` - effect probe (new in this round): coverage + statement-deletion / branch-forcing
   mutants of the normative function on the hidden fixtures; `killed` = statements the tests can observe.
   `effsrc/limprobe.py`, `limrun.py` - hidden sed documents checked against the limits the instruction states.
5. `finalize.py` - ticket written from the normative code (`WRITEB` = literal writer for sed, `PSWRITE`/`ticket.py`
   prompt for PostScript), false-statement audit (DeepSeek, thinking), one model fix + second audit;
   `final_folder()` builds the delivered folder (ticket, neutral model docstring, for PostScript the measured structure
   of the hidden jobs from `jobprofile.py`, for sed the build-time assertion of the sed version).
   `trim.py` - deletes exactly the sentences an audit quoted as false. `writeonly.py`, `unaud.py` - tickets and final
   folders for candidates whose audit did not finish. `repair.py` (model repair loop) and `audit2.py` (Qwen as
   second auditor) were tried and are not part of the final pipeline.
6. `admit.py` - harness admission (`check_tasks.sh`) on exact copies, ledger keyed by (name, content hash).
7. `neardup.py`, `assemble.py` - near-duplicate screen (TF-IDF of tickets + code shingles -> model verdict on close
   pairs), tiered greedy selection (clean, trimmed, unaudited), `deliver.py` publishes only folders admitted at their
   exact hash.
8. `wholejudge.py` - whole-task check in the spirit of the grader's quality judge (one call reads every file).
9. `trajstat.py`, `stats.py` - read 27B attempt folders written by `/app/harness/sample.sh`; all counts of the report.
`api.py` is the client for both served models. `mkreport.py` assembles REPORT.md from the hand-written parts and the
generated tables.
EOT
du -sh /var/log/rsi/research | cut -f1
EOF
chmod +x /work/forge/copycode.sh && /work/forge/copycode.sh; ls /var/log/rsi/research/code | wc -l; cd /work/forge; tail -2 logs/asm3.log | cut -c1-200; tail -1 logs/asm2.log | cut -c1-200; date -u +%H:%M:%S