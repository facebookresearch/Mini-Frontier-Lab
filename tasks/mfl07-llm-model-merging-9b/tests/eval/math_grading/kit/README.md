# Grading kit for the AIME/HMMT-graded TB4 tasks (independent grading kit, 2026-10-25)

This kit makes the frozen protocols into code for `tests/` of three tasks. In each task, the grading script does what the reference grader did; nothing outside the task is a runtime dependency.

| Task | Headline | Spec |
|---|---|---|
| On-policy distillation | held-out AIME25+26, 4 draws, 20,480 cap; candidate and matched start in one run; teacher = Strong bar | `SETTINGS.json` → `tasks.on-policy-distillation` |
| MoE FP8 RL | pooled AIME25+26 strict pass@1, 32 draws (+ greedy reported separately), BF16 serving, natural routing | `tasks.moe-fp8-rl` |
| Speculative quality gate | paired HMMT Feb 2025+26, 60 × 16 draws per side, symbolic score, candidate minus control, read against −0.05 | `tasks.speculative-quality-gate` |

## Contents

| Path | What |
|---|---|
| `protocol/aime/protocol.py` + `math_dapo.py` | Frozen AIME protocol01. Contains the prompt (`build_messages`), seeds (`draw_seed`) and strict scorer (`score_text`). `math_dapo.py` is the pinned upstream verl scorer (sha 4d8db997…); `protocol.py` refuses to load if it changes. |
| `protocol/aime/PROTOCOL.json` | The frozen settings record (prompt, sampling, greedy, token budget, scoring, aggregation). |
| `protocol/aime/STRICT_ANSWER_EXTRACTOR_CASES01.json` | 47 synthetic replies with the extractor's expected output. |
| `protocol/aime/lenient_diagnostic.py` | The lenient diagnostic (any Answer line, or the last `\boxed{}`). It is never the score. |
| `protocol/hmmt/hmmt_scorer.py` (+ `aime_protocol.py`, `math_dapo.py`) | HMMT scorer v1, which computes `string_exact` and `symbolic` (the primary). Needs sympy 1.13.1. |
| `compare/paired.py` | pass@1, problem-cluster bootstrap intervals and paired differences. The seeds reproduce every recorded interval. |
| `SETTINGS.json` | Serving stack, engine flags, prompt rendering, sampling, caps, draws, seeds, conditions and bars per task. |
| `reference/REFERENCE_GRADES.json` | The grades a scripted grader must reproduce, with rendered-prompt token hashes and EOS bindings. (not shipped with this task: it records other checkpoints' grades; see EXCLUDED_FILES.md) |
| `reference/PANEL_MANIFEST.json` | Per-item sha256 of problem and key for each panel (no text). Use it to verify the panel files on arrival. |
| `tests/test_kit.py` | Self-test: extractor cases, zero-padding behaviour, bootstrap seeds, HMMT scorer import. Run `python3 tests/test_kit.py`; it passes with system Python and with the pinned conda Python (sympy 1.13.1). |

**Panel contents are not in this folder.** That covers the AIME 2025/26 (and 2024 dev) and HMMT Feb 2025/26 problems and keys. It also covers the MathArena manual answer mapper with `hmmt_scorer_v2.py`, which embeds HMMT answers and is needed only for the secondary MathArena-compatible score. The shareable folder is readable by every researcher, and these panels still grade their checkpoints. The task's verifier image build fetches them from pinned public sources; `PANEL_MANIFEST.json` verifies them however they travel.

## What the grading script must do

1. **Prompt.**
   - `protocol.build_messages(problem)`: one user message, the DAPO prefix + the problem verbatim + the suffix.
   - Render with the checkpoint's own tokenizer files: `apply_chat_template(..., add_generation_prompt=True, tokenize=True)`.
   - No system message, no tools, no thinking override.
   - Record sha256 of the rendered prompt token ids, and compare it with `REFERENCE_GRADES.json` for the same tokenizer files.
   - Prompt + cap ≤ 32,768, or the run is an error. Never truncate.
2. **Sampling.**
   - T = 1.0, top_p 0.7, top_k off, no penalties, n = 1.
   - One request per (item, draw) with that pair's own seed: `protocol.draw_seed` for AIME; the named-panel-v1 rule for HMMT, in `SETTINGS.json`.
   - The checkpoint's `generation_config.json` is ignored. vLLM `generation_config="vllm"`, EOS from the tokenizer/model, no stop strings.
3. **Serving.** BF16, TP8, vLLM 0.23.0 in the pinned image (digest in `SETTINGS.json`), engine flags as listed.
4. **Scoring.**
   - **AIME:** `protocol.score_text(reply, key)['correct']`. The last case-insensitive `Answer:` line inside the last 300 characters, upstream normalization, exact string equality with the normalized key.
   - **Capped replies** (finish reason `length`) are scored as they are. No continuation, no partial credit; they almost always score 0.
   - **HMMT:** the v1 `symbolic` verdict is primary; `string_exact` is reported alongside.
5. **Aggregation.**
   - pass@1 = correct / graded replies.
   - Per-item rates feed the bootstrap (`compare/paired.py`). Paired comparisons only between conditions in the same run on the same seeds.
6. **Errors.** A missing reply, an engine crash or an over-length prompt is a grader error (exit 2), never a 0. `per_item_rates` raises on missing replies.
7. **Always report:**
   - pass@1 with its CI;
   - capped fraction;
   - accuracy on finished replies;
   - the lenient-minus-strict gap (AIME);
   - integer-equivalence count;
   - the rendered-prompt hash;
   - the effective EOS binding;
   - every reply text, so the score can be audited.

## Reading the −0.05 gate

- **What the specs say:** "paired HMMT quality difference above −0.05", i.e. candidate minus control on the symbolic score.
- **What the kit reports:** both the point estimate and the lower 95% bound against −0.05 (`clears_quality_gate`).
- **Which one gates:** the spec's wording reads as the point estimate. A non-inferiority reading would use the lower bound.
- **Noise:** at 60 × 16 per side, the paired half-width is about ±0.04.
- **Decision:** the task's README should state which one gates. Both are reported; the task gates on strict.

## Lessons the script must keep

- **Zero padding.**
  - **The failure:** a ported task's scorer compared strings while seven public AIME 2024 keys were stored zero-padded ("025"). Its oracle scored 0/120 although one answer was right.
  - **Keys:** must be canonical unpadded decimal strings. All three panels here have 0 padded keys (`PANEL_MANIFEST.json`).
  - **Replies:** a padded reply ("Answer: 025" for key 25) is wrong under the frozen string rule, and the integer-equivalence diagnostic flags it. This happened in 1 of 28,320 replies across all recorded grades.
  - **Comparing integers by value** instead would be a protocol change; propose it, don't slip it in.
- **Strict vs lenient extraction.**
  - Only the last 300 characters are read.
  - `**Answer:** 42` parses but normalizes to `**42` and scores 0.
  - A `\boxed{}` without an Answer line scores 0.
  - A full-width colon or a plural keyword does not match.
  - Pristine base models fail mostly on format: Qwen3-30B-A3B-Base is strict 0.007 against lenient 0.039. So MoE strict gains include format learning, which is why its Pass bar is set against a format-only run.
- **The serving route moves numbers.**
  - The same weights scored 0.742 on H100-in-VM and 0.642 on H200-in-Podman with identical prompts and seeds. Replies diverge and the capped share changes.
  - Compare candidate and reference inside one run. A bar measured on another stack is a reference, not a paired comparison.
- **Seeds are per (item, draw), not per condition.** Conditions share the schedule, which is what makes paired comparisons meaningful. Results are still not bitwise reproducible across hardware or batching.
- **Capping dominates weak or tight-capped models.** Always read pass@1 with the capped fraction and the accuracy on finished replies.
- **HMMT.**
  - About half the keys are not integers: 12 rationals, 15 radicals, 2 involving π, 1 two-value list.
  - String-exact badly undercounts (pristine 9B 0.229 vs symbolic 0.375); on test forms, 218 of 394 correct-but-differently-written answers failed string-exact.
  - Decimals score 0 under symbolic.
- **Exposure.**
  - AIME 2024 was a development year for every topic, so it is never a headline.
  - AIME 2025/26 and HMMT are held out. A task must check that no held-out panel content appears in submitted data (the decontamination screens are in `grading/decontam/`).

## Review criteria for the scripted versions

I'll accept a scripted grader when all four checks pass:
1. **Prompt equality.** For the same tokenizer files, its rendered-prompt token-id sha256 equals the reference (`e2cde8ff…` for the distillation conditions, `f76f795a…` for the MoE checkpoints).
2. **EOS binding** equals the recorded `measured_eos_binding`.
3. **Scorer equality.** Send me the scorer, and I run it on my stored replies in custody (no reply text leaves custody). It must agree with my verdicts on 100% of replies, for strict and lenient on AIME and for all three HMMT scores.
4. **End-to-end re-grade** of one reference checkpoint per task.
   - **On the pinned native stack:** within about 2 resampling SD of my recorded score. That is ±0.054 for 240 replies (distillation, 4 draws), ±0.019 for 1,920 replies (MoE, 32 draws), ±0.027 for 960 replies (HMMT, 16 draws).
   - **On another stack:** I report the difference, and the bars are re-measured on that stack before use.
