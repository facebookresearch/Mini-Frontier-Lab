cat > /var/log/rsi/research/parts/2.md <<'EOF'

## 2. What the judge rejects, with examples from my own candidates

The judge bullet in the instruction: nothing the tests or the solution require may be contradicted by the instruction or left
unstated; output files named exactly; Python dependencies pinned. CONTEXT.md adds the measured side: in a review of 30
counted tasks from earlier deliveries 28 had a material mismatch between instruction and tests, and the current judge rejects a
much larger share of the tasks the 27B failed than of those it solved. Round 1 showed that a public executable definition
makes the judge accept nearly every task. I therefore asked a narrower question: *when the definition is public and
normative, what can still be wrong?* I found three things in my own candidates; each got its own check.

**(a) The prose contradicts the public model.** The policy code is written by a model from a one-line brief, and it is often
a buggy implementation of the brief; any description written by a model (the draft docstring, or a rewrite) drifts back to
what the brief intended. The tests follow the code, so the instruction then states a behaviour the tests contradict - the
exact defect the judge looks for, even though "the code is the definition" is also stated. Found by my auditor (DeepSeek,
thinking, sentence-by-sentence against the code) in candidates that had passed admission and the capture comparison:
- `undo-redo-section-stack`: ticket "the most recent snapshot is popped from the undo stack"; the code calls `popleft()`
  (oldest first).
- `mount-table-options-accumulator`: ticket describes one queue per mount point; the code keeps one global queue and never
  reads its two maps, so options given for `/mnt` are flushed onto the next line of any other mount point.
- `cross-reference-alias-chain`: ticket "each `@name` is replaced by the alias value"; the code replaces only the first
  reference and drops the rest of the line.
- `scope-gated-suppress-removal`: ticket "scopes deeper than three levels are ignored"; the code sets the depth to 3 on every
  scope-open line.
- `resolve-subprogram-call-arguments` (G-code): draft says subprogram calls are expanded with their parameters; the flag
  that starts a definition is never set, so every call line becomes `(undefined subprogram N)`.
First-audit numbers are in section 3: for sed policies the first description was wrong far more often than right.

**(b) Draft docstrings promise things about the inputs.** Drafts contain lines such as `rows: int (1..50)` or "names
cannot contain double quotes"; the hidden generator does not know about these promises, and a stated range that the
fixtures exceed is a contradiction. My fix: delivered model files carry a one-line neutral docstring, tickets are forbidden
to promise anything about inputs, the sed frame states the real limits of hidden documents (enforced by the verifier's
generator bounds), and for PostScript the frame publishes the measured structure of the hidden jobs (keys, types, integer
ranges, array lengths) computed from the hidden jobs themselves by `jobprofile.py`.

**(c) Dead behaviour.** A policy whose described mechanism never runs is both a spec defect (the instruction describes
something the tests never require, or contradicts it) and an easy task: the 27B solved `resolve-subprogram-call-arguments`
twice in 16 and 23 steps with a two-line sed script after grepping the model for the flag assignment. My check is
programmatic (section 3, effect probe).

What the judge is known to accept and I kept: output file named exactly (`/work/filter.sed`, `/work/layout.ps`), the exact
command line that runs it, resource limits stated, the tool version pinned in the Dockerfile
(`ghostscript=10.0.0~dfsg-11+deb12u8`), no third-party Python packages anywhere (tests use the standard library only), result
encoding and comparison rule stated in full.
EOF
cd /work/forge && grep -c "^SPEC " logs/specP1.log; grep -c "^SPEC " logs/specS1.log; grep -c "^REPAIR " logs/repair1.log; python3 trajstat.py samp/s1/run | grep -v "{}" | grep -v resolve-sub | cut -c1-150; python3 trajstat.py samp/s2/run | grep -v "{}" | cut -c1-150; date