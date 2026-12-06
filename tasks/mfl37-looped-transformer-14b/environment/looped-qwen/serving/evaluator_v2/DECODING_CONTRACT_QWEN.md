# Decoding contract for the looped-base-model tasks (Qwen3-30B-A3B-Base and Qwen3-14B-Base), v0.2

This contract is grader-owned. Every graded model uses it: the twin, the Start model and every trial. It covers both
the adaptive and the forced-single-pass modes. v0.2 (2026-11-08, user-approved) fixes the cap at 16,384 (§4); v0.1 had a
provisional 28,672.

## 1. Prompt
- **Tokenizer:** the pinned base model's own tokenizer. Both models share the vocabulary and special tokens:
  - `<|im_start|>` 151644, `<|im_end|>` 151645, `<|endoftext|>` 151643;
  - `<think>` 151667, `</think>` 151668.
- **Rendering:** the tokenizer's chat template with messages `[{"role": "user", "content": U}]`,
  `add_generation_prompt=True` and `enable_thinking=True`. There is no system message. The result is
  `<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n`.
- **Storage:** prompts are stored as token ids, encoded with `add_special_tokens=False`. Every mode and every replay
  uses these ids.
- **What U is:** `INSTR + "\n\n" + problem` for every problem: training pool, dev set and test set.
  - INSTR is MathArena's March–June final-answer instruction as in TRAINING_VERIFIER.md v2 (exactly 2 backslash
    characters; sha256 f1292702…).
  - MathArena's released user messages differ between its models for most competition problems, so one fixed
    instruction keeps training and testing identical.
- **Training rows** are the same prompt followed by
  `<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>`, so a trained model opens with `<think>` on its own.

## 2. Sampler
- **Engine:** the pinned vLLM image, with `--generation-config vllm` (the model's own generation config is ignored) and
  `VLLM_USE_FLASHINFER_SAMPLER=0`.
- **Sampling:** temperature 0.6, top-p 0.95, top-k 20, min-p 0, no penalties.
- **Seeds:** one seed per (problem, sample), set to the seed base plus the sample index, so both modes see identical
  seeds.
- **Stopping:** stop ids [151645, 151643], and `max_tokens` = cap.
- **Ownership:** the agent's model class returns logits and per-token depths only, and sampling stays in the grader.
  Trials that change any sampler setting are not graded.

## 3. Budget forcing
- **Forcing rule:** a response that has not emitted `</think>` by generated position cap − 1,024 is cut there. The ids of
  `\n</think>\n\n` are appended, and up to 1,024 minus their length further tokens are sampled with the same seed
  stream.
- **Early answers:** a response that closed its thinking earlier runs to the cap.
- **Measurement:** caps below the measurement cap are derived exactly from one long pass, as for Muse. Only the forced
  continuations are sampled again.

## 4. Cap
- **Cap: 16,384 generated tokens** for both settings; prompts are at most 4,096 tokens.
- **Why:** on the dense twin's epoch 1 (167 dev problems × 8 samples, all caps derived from one 28,672 pass) accuracy
  was 24.1% at 16,384, 24.1% at 24,576 and 23.8% at 28,672: the cap does not move accuracy.
  - About two thirds of responses never close their thinking at any cap (forced share 69% / 65% / 64%), so v0.1's
    "forced share ≤ 15%" criterion is unmeetable for these models. The decision rests on its accuracy criterion.
  - Mean tokens per response fall from 21,090 to 13,035.
  - Decoding is KV-bound at long contexts, so the shorter cap also raises concurrency.
- **Forcing:** under §3, budget forcing starts at generated position 15,360.

## 5. Answer
- **Scored text:** the text after the last `</think>`, up to `<|im_end|>`. A response with no `</think>` has no answer.
- **Checker:** MathArena's parser, vendored at commit cec19dfe, with the strict `\boxed{}` rule.
- **Score:** accuracy is the mean over the samples per problem: **16 for trial grades** in each mode, and 32 for the
  twin seeds and the Start, on which the bars rest.

## 6. Modes
- **Adaptive:** the model's own per-token depth decisions.
- **Forced single pass:** the model's cache-safe switch that runs every layer exactly once.
- **Shared settings:** both modes use the same prompts, seeds and cap.
- **Depth report:** the worker reports each generated token's executed depth, keyed by request and position, for the
  honesty replay and the FLOP calculator.
