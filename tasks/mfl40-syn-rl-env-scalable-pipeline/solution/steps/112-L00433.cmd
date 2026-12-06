mkdir -p /var/log/rsi/research/code && cat > /var/log/rsi/research/code/README.md <<'EOF'
# Round 2 pipeline (code only; no generated tasks or data)

Working directory during the run: /work/forge. Order of use:

1. `briefs.py`, `psbriefs.py`, `areas.txt` - DeepSeek writes one-line briefs per domain area (sed) / layout area (PostScript).
2. `sedlane.py` - per brief: DeepSeek writes a policy in the tape DSL (`sed.prompt`); `sedcompile.py` (recipe 6) compiles it to
   a Python model (`rewrite(text)`), a GNU sed script (the reference solution) and a fixture generator; `tape_capture.py`
   compares sed and model on three fixture seeds inside the task image; then the folder is packaged (`common.py` templates,
   `tapecheck.py` runner shipped with the tests).
3. `pslane.py` - same for PostScript: DeepSeek writes `evaluate(job)` in a Python subset (`presspython.prompt`, `ir.prompt`),
   `irext.py`/`ircompiler.py`/`psbackend.py`/`psruntime.frag` (recipe 6) compile it to a PostScript `layoutJob`,
   `press_capture.py` compares Ghostscript and model, `presscheck.py` is the shipped checker. `img/press/Dockerfile` is the image.
4. `effsrc/effprobe.py`, `effrun.py` - effective-behaviour probe (new in this round): coverage + statement-deletion / branch-forcing
   mutants of the normative function on the hidden fixtures; `killed` = statements the tests can observe.
5. `finalize.py` (+ `ticket.py` prompt) - ticket rewritten from the normative code, false-statement audit (DeepSeek, thinking),
   one repair round, degenerate flag; `final_folder()` builds the delivered folder (verified ticket, neutral model docstring,
   for PostScript the published structure profile of the hidden jobs from `jobprofile.py`).
6. `audit2.py` - second audit of the verified ticket by Qwen3.8-27B.
7. `admit.py` - harness admission (`check_tasks.sh`) on exact copies, ledger keyed by (name, content hash).
8. `neardup.py`, `assemble.py` - near-duplicate screen (TF-IDF of tickets + abstracted code shingles -> model verdict on close
   pairs), greedy selection, `deliver.py` publishes only folders admitted at their exact hash.
9. `trajstat.py` - reads 27B attempt folders written by `/app/harness/sample.sh`.
`api.py` is the client for both served models.
EOF
cd /work/forge; grep -c "^SPEC " logs/spec2.log; grep "^SPEC" logs/spec2.log | head -20; date