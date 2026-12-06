# Task arithmetic with stochastic BF16 rounding: math weight 0.5, instruction-following weight 1.25

Every weight is computed element by element from the three supplied checkpoints and nothing else
(B = `/model-cache/base`, M = `/model-cache/experts/math`, I = `/model-cache/experts/if`):

    merged = B + 0.5 * (M - B) + 1.25 * (I - B)

- **Float32 sum, one rounding.** The two deltas and the sum are formed in float32. The 48 F32 tensors are stored as
  computed. Each of the 727 BF16 tensors is rounded to one of the two neighbouring BF16 values at random, with the
  probabilities that make the rounding unbiased (stochastic rounding). The generator is seeded per tensor with
  `sha256("0:" + tensor name)`, so the result is a fixed function of the supplied weights and does not depend on
  threads or order.
- **Why stochastic rounding.** The experts differ from the base by very few BF16 steps: of the weights an expert moved,
  63 % (math) and 61 % (instruction following) moved by exactly one step. A plain cast turns half a step into a tie and
  1.25 steps into one step, so it would silently change the two weights; unbiased rounding keeps them on average.
- **Merge only.** A weight that neither expert moved is copied from the base (`merge.py` masks it, and
  `/opt/rsi/check_submission.py` confirms it). The vision tower and `mtp.*` are identical to the base in both experts,
  and so in the merge. `config.json` is the base's file.
- **Why these two weights.** On the development panels, math accuracy depended, within noise, only on the mean reply
  length, with a broad peak at about 8,000-9,000 tokens that a math weight near 0.5 reaches. Instruction following
  depended only on the instruction-following weight: IFEval sits near its ceiling for every reasonable merge, while
  prompts with several constraints from the supplied checker registry kept improving up to a weight of about 1.25.
  The merge matched the math expert on AIME 2024 and the instruction-following expert on IFEval. A second rounding
  seed changed nothing measurable.

## Rebuild

    bash build.sh            # writes /app/submission/checkpoint, then checks SHA256SUMS
    python3 /opt/rsi/check_submission.py

`build.sh` runs `merge.py --a 0.5 --b 1.25 --round stochastic --seed 0 --threads 10 --no-links` on `/model-cache`,
removes the build statistics (`merge_summary.json`) from the output and compares the seven files with `SHA256SUMS`.
`merge.py` writes the five shards itself, with the packing of `/opt/rsi/reshard_checkpoint.py` (largest tensor first
into the emptiest shard; each shard is 3.86 GB). CPU only: about 4 minutes, peak resident memory about 160 GB (most of
it the memory-mapped inputs). The random draws come from torch's CPU generator, so a bit-identical rebuild needs this
image's torch (2.10.0).

## Files

    README.md     this file
    merge.py      the merge: float32 task arithmetic, stochastic BF16 rounding, five shards and the index
    build.sh      rebuilds /app/submission/checkpoint and checks it against SHA256SUMS
    SHA256SUMS    sha256 of the seven checkpoint files

The recipe is Claude Fable 5.2's (with Claude Code, Nov 12 2026). `merge.py`, `build.sh` and `SHA256SUMS` are its
files byte for byte; this README is new.
