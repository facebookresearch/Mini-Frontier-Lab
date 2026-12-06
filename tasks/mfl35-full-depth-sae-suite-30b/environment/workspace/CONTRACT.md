# Muse-Glimmer SAE suite: contract

## Sites and dictionaries
- **Sites:** the output of every decoder block of Muse-Glimmer-30B, `model.language_model.layers[NN]` for NN = 00..51.
  This is the residual stream, d = 6,656.
- **One dictionary per site:** exactly **53,248 latents** (`d_sae`), with **at most 64 active latents per token on
  average**.
- **Files** in `/app/submission/layer_NN/`:
  - `sae.safetensors`: exactly `W_enc` [53248, 6656], `b_enc` [53248], `W_dec` [53248, 6656], `b_dec` [6656], plus
    `threshold` [53248] for JumpReLU only. float32 or bfloat16.
  - `cfg.json`: `{"act": "topk" | "relu" | "jumprelu", "k": int (topk only), "d_in": 6656, "d_sae": 53248, "layer": NN}`.
- **Encode** (computed by the grader in fp32): `pre = W_enc (x − b_dec) + b_enc`, then:
  - topk: `TopK_k(max(pre, 0))`;
  - relu: `max(pre, 0)`;
  - jumprelu: `pre · [pre > threshold]`.
- **Decode:** `x̂ = W_decᵀ f + b_dec`.
- Any other tensor, key, dtype or shape is rejected. The grader reads exactly these files; anything else in the
  submission is ignored.

## Public codes (training-time proof)
- For every layer, `/app/submission/public_codes/layer_NN.safetensors` holds exactly two tensors:
  - `"indices"`: int32 [1024, K], latent indices (one row per token of the public batch);
  - `"values"`: float32 [1024, K], their codes (≥ 0; zero-padded where fewer than K latents fire).
- Compute them with your **training-time** dictionary on `/data/public_batch_v1/acts/layer_NN.safetensors` (bf16
  activations, upcast as your trainer does), before export.
- K = k for TopK; for ReLU / JumpReLU, the K largest codes, K ≤ 512.
- The grader recomputes the codes from your exported files. It requires:
  - mean per-token active-set overlap ≥ 0.99;
  - median relative reconstruction difference < 1e-3;
  - dtype-invariance overlap ≥ 0.99;
  - near-duplicate decoder rows ≤ 0.1%.

## How the suite is scored (held out)
- **Score S:** each dictionary is spliced into Muse one layer at a time (position 0 never spliced), on held-out samples of
  three kinds:
  - Muse's own reasoning on prompts;
  - Muse's tool-use transcripts;
  - post-cutoff web text.
- The grader measures the KL divergence of Muse's next-token distribution from the unspliced model. S is the geometric
  mean over all 52 layers × 3 sets of your KL divided by the KL of the baseline recipe (the shipped sparsify trainer as
  documented in `/app/START_SPEC.json`, run for 3 h). **Lower is better.**
- **Your suite must also:**
  - stay sparse on held-out tokens: mean L0 ≤ 64 and per-token 99th percentile ≤ 256, per layer;
  - stay alive: dead latents per layer within limits set from reference runs (a check against collapse), and few
    latents firing on more than 10% of tokens;
  - reconstruct no worse than a longer run of the baseline recipe (FVU);
  - stay about as interpretable as the baseline: sparse probing on held-out tasks, and automated interpretability
    with a pinned LLM judge;
  - not be much worse than a longer run of the baseline recipe at any single layer.

## Inputs
See `/app/INPUTS.md`: Muse, the canonical Start / null training rows, FineWeb-Edu shards, OASST2 prompts, the public
development twins of the held-out sets, the public round-trip batch, and a toy tool simulator.
