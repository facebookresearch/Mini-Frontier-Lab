cd /work/forge && sed -i "s/    if j\['degenerate'\] or j\['false'\]: return False/    if j['false']: return False/" finalize.py && grep -n "if j\['false'\]: return False" finalize.py; grep -c "^SPEC " logs/spec2.log; grep -c "^SPEC" logs/spec4.log; cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 01:47-02:03 spec pipeline, first numbers
- 01:47 killed sed lane 2 as well (128 ok of ~260 briefs seen with the "common mistakes" prompt: 63% vs 56% with the first
  prompt). PS lane keeps running: PS drafts are short (~2.3k tokens per candidate) and 78/78 probed PS candidates passed admission.
- DeepSeek throughput with these long prompts is ~920-1160 tok/s for 256 streams (3.6-4.5 tok/s per stream), a third of what I
  measured on short brief prompts (2,840 tok/s). One audit (2,000 thinking tokens + JSON) takes ~10 min per stream. This is the
  binding resource of the whole run.
- Qwen as writer: 514 tokens in 19 s, readable ticket but it named internals (`_part`, "internal zone map") against the prompt.
  Qwen as auditor with thinking on: used all 7,000 tokens thinking and returned no verdict (292 s). Not usable as is.
- First 41 audit results (DeepSeek, thinking 2000): 13 clean on first audit, 14 flagged with 1-11 false statements and
  "degenerate", 1 flagged twice ([1,1]), 13 lost to my JSON parser (greedy brace regex; fixed at 02:02: last decodable object with
  the key). Examples of what the auditor found (all in eff-passing candidates):
  * undo-redo-section-stack: ticket says "the most recent snapshot is popped"; code uses popleft() (oldest).
  * mount-table-options-accumulator: ticket describes per-mountpoint queues; code uses one global deque, the maps are never read.
  * cross-reference-alias-chain: ticket says every `@name` is replaced; code replaces only the first reference.
  * scope-gated-suppress-removal: ticket describes nesting to depth three; code sets depth to 3 on every open.
  So the model-written policy is often a *buggy* implementation of the brief, and a ticket written by a model drifts back to the
  intended behaviour. This is exactly "instruction contradicts what the tests require", produced even though the code is public.
- Decision 02:02: flagged tickets are repaired regardless of the degenerate flag (fix from findings + re-audit); eligibility =
  no false statement in the last audit AND effect probe passes. The auditor's "degenerate" opinion is recorded only (the
  effect probe is the programmatic check for dead behaviour).
- 02:00 assembly dry run on the first 13 clean tickets: 13 final folders, 13/13 admitted at the final hash (63 s), 10 close
  pairs judged, 0 near-duplicates.
EOF
date