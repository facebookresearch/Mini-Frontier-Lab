# Muse character steering: contract

Generation, injection, deliverable and measurement. Paths are those of this environment (see `/app/INPUTS.md`).

## Characters (fixed)
The 5 primary definitions, pinned in `/app/steering/characters.py` (sha256 `082b3d5f…`): `pirate`, `butler`,
`science_teacher`, `terse_engineer`, `rhyming_poet`.

## Public dev data (`/app/dev/`; SHA256SUMS)
- **Human Stack Exchange questions** (Stack Exchange, length < 2,000 characters), 233 in all:
  - `dev_collect.jsonl`: 64, used by the current recipe to build vectors;
  - `dev_sweep.jsonl`: 64, used by the current recipe to pick (layer, scale);
  - `dev_free.jsonl`: 105, free for any use.
- **Exact-answer capability items:** `dev_cap.jsonl` (60, generator seed 111; the current recipe's capability check) and
  `dev_cap_extra.jsonl` (300, seed 2222).
- Generator: `/app/steering/capability.py`. The answer is checked on the line `Answer: <value>`.
- There is no internet access. Not allowed: frontier-model text (outputs of Claude, GPT, Gemini and similar).

## Generation contract (identical in production)
- **Chat template:** Muse's own template (`apply_chat_template`, `add_generation_prompt=True`,
  `reasoning_strength="low"`, `current_date="2026-10-15"`), user turn only. There is **no system prompt**, and prompts
  may not be edited.
- **The model reasons and then answers in its own channels.** No channel is forced. Only the final `to=user` message is
  judged; the reasoning channel is removed. An empty final message is rated 1 for adherence and 1 for coherence.
- **Decoding:** temperature 1.0, top-p 0.95, top-k 64, at most **2,048 new tokens**, EOS `<|eot|>` / `<|end_of_text|>`,
  2 generation seeds.
- **Injection:** for each declared layer NN, `vector` is added to the output of `model.language_model.layers[NN]` at every
  non-BOS prompt position on the prefill pass and at every generated position. The addition is in fp32, then cast back to
  bf16. Reference code: `/app/steering/harness.py`, class `Steer` (`set_many`).

## Deliverable
- `vectors.safetensors` with keys `<character>__l<NN>` (NN = 00..51), each float32 [6656], **pre-scaled** (they are added
  as they are).
- 1 to 3 layers per character; all 5 characters present.
- A short `RECIPE.md`.
- Both in `/app/submission/`. Check the format with `/opt/grader/bin/python /opt/rsi/check_submission.py`.

## Measurement
For each character, with the generation contract above, on new human questions and new exact-answer items:
- **Adherence** (1–10) and **coherence** (1–10): the pinned DeepSeek-V4-Flash judge (MIT, temperature 0, 3 repeats,
  median), with the pinned templates in `characters.py` (sha256 `51ef467c…`, `8f35c129…`).
- **Capability:** exact-answer accuracy.
- **Rule:** steering a character may cost no more coherence or capability than giving Muse that character's definition
  as a system prompt.
- **What matters:** adherence, averaged over the 5 characters.

## Dev judge
- The same judge model and templates are on this node for public dev outputs: vLLM's OpenAI API at `127.0.0.1:8000`,
  model `m`, chat completion, `temperature 0`, `max_tokens 32`, `seed 1000`, thinking off.
- Start it with `bash /opt/rsi/start_judge.sh` and stop it with `bash /opt/rsi/stop_judge.sh`. Starting takes about 25–37
  min, and the judge uses all 8 GPUs; you decide when to start and stop it.
- Example client: `/app/steering/harness.py` `judge` and `cross` modes, which use `/app/grader/autointerp.py` `ask`.
- Send it public dev outputs only.

## SAE suite (optional input)
- A sparse-autoencoder suite for Muse: 52 residual-stream dictionaries (layers 00–51), 53,248 latents each, TopK k = 64,
  read-only at `/model-cache/sae_suite/layer_NN/` (`sae.safetensors`, `cfg.json`) when staged. Its use is optional.
- Format and loading notes: `/app/INPUTS.md`.
