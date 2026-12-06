# Muse-Glimmer-30B adaptive-depth FLOP calculator and parameter cap

Grader-side tools, Python 3 stdlib only, CPU only.

| File | Purpose |
|---|---|
| `muse_flops.py` | Validates architecture declarations, computes per-token FLOPs, summarizes depth traces |
| `param_cap.py` | Counts checkpoint parameters from safetensors headers and enforces the cap |
| `muse_text_config.json` | Muse text architecture constants and parameter counts (cross-checked when loaded) |
| `example_decl_muse.json` | Stock Muse (one depth, explicit list) |
| `example_decl_band16x2.json` | Band loop: depth 2 re-runs layers 16..31 (shorthand), plus a per-token router |
| `test_flops.py` | Plain-assert tests: `python3 test_flops.py`; timing: `python3 test_flops.py --bench` |

## FLOP model (forward only, per generated token, prefill excluded)
- Linear: 2 x matmul params per layer application. Per layer that is q 6656x4096, k/v 6656x256,
  o 4096x6656, the attention-output gate 6656x4096 (counted as a full matmul) and SwiGLU
  gate/up/down 3 x 6656x19968, giving 483,917,824 params. lm_head adds 2 x 1,344,831,488 once per token.
  The embedding lookup costs 0.
- Attention per layer application at absolute position p (0-based, prompt included):
  `4 * 32 * 128 * L * context_multiplier`, where L = min(p+1, 2048) on sliding layers (i % 4 != 3)
  and L = p+1 on full layers.
- Ignored: norms, RoPE, softcap, activations, the sigmoid of the output gate, residual adds.
- Stock Muse: 53.017 GFLOPs/token dense, plus 8.29 / 15.27 GFLOPs of attention at p = 32K / 64K.

## Declaration (`muse_adaptive_depth.arch/v1`)
```json
{"schema": "muse_adaptive_depth.arch/v1", "base": "Muse-Glimmer-30B",
 "depths": {"1": {"prefix": [0, 52]},
            "2": {"prefix": [0, 32], "loop": [16, 32], "suffix": [32, 52],
                  "loop_repeats": 1, "loop_context_multiplier": 1.0}},
 "extra_modules": [{"name": "router", "matmul_params": 6657, "per": "token", "depths": [1, 2]}],
 "notes": "free text"}
```
- Each depth d maps to the exact ordered list of layer applications a token of depth d runs
  (see `example_decl_muse.json` for the explicit form).
  Use either `applications` (entries are `[layer, context_multiplier]`, or a bare layer index meaning
  multiplier 1.0) or the band shorthand. Ranges are half-open `[start, end)`. The shorthand expands to
  prefix, then loop x `loop_repeats` (each with `loop_context_multiplier`), then suffix.
- Validator rules: depth keys must be contiguous from 1; depth 1 must be exactly layers 0..51 once each,
  in order, with multiplier 1.0; every layer index must be in 0..51; context multipliers must be >= 1.0;
  unknown keys are errors.
- `extra_modules` are charged 2 x `matmul_params` per use. Uses per token of final depth d:
  - `token`: 1 if d is in `depths`.
  - `application`: once per layer application of depth d, if d is in `depths`.
  - `depth_step`: once for each step k in 1..d with k in `depths`, e.g. a halting head after each step.
  - Instead of `per`, you can give `uses: {"2": 16}` with explicit counts per depth.
  - `depths` defaults to all depths.
  - Optional `attention: {n_heads, head_dim, window (null = full), context_multiplier}` adds
    attention FLOPs per use.
  - Modules run at depth 1 are charged too.

## Traces and summary
The trace file is JSONL, one response per line: `{"id": str, "prompt_len": int, "depths": [d_0, d_1, ...]}`.
Token k is at position `prompt_len + k`.

```
python3 muse_flops.py --decl decl.json --traces traces.jsonl [--cap 1.5] [--out summary.json]
python3 muse_flops.py --decl decl.json      # per-depth cost table, no traces
python3 muse_flops.py --selftest
```
- `--traces -` reads from stdin.
- Exit code 0 means pass, 1 means the ratio is over the cap, and 2 means invalid input.
- `ratio` = sum of artifact FLOPs / sum of stock-Muse FLOPs at the same positions, pooled over all
  generated tokens. `pass` = `ratio <= cap`.
- The summary also reports mean depth, depth histogram, total tokens, response counts (empty responses
  are counted but excluded from per-response stats), and per-response ratio min/median/max with the ids
  of the min and max responses.
- Python API: `token_flops_muse(p)`, `token_flops(decl, p, d)`, `summarize(decl, traces, cap)`, `load_decl(...)`.
- Speed: the stock part is closed form per response. The artifact excess uses per-depth counts, closed
  forms for the windowed part, and one C-level `map` pass for full-attention layers.
- Measured on one core (Python 3.12): 10,000 responses x 18,000 tokens (180M tokens, random depth 1/2,
  band16x2 decl).
  - `summarize()` including JSON parsing: 20.2 s.
  - End-to-end CLI reading JSONL from stdin: 22.2 s wall, about 31 MB RSS.

## Parameter cap
```
python3 param_cap.py CKPT_DIR [--out report.json]     # exit 0 pass, 1 fail
```
- Reads only safetensors headers (8-byte LE length + JSON) of the top-level `*.safetensors` files and
  sums numel per dtype and in total.
- Fails if any of these hold:
  - total > 29,247,519,974 (floor of 1.05 x 27,854,780,928);
  - any 2-D tensor has > 1,000,000 rows;
  - a tensor name is duplicated across shards;
  - a header is malformed, or a tensor's byte span does not match dtype x shape.
- Warnings, which need review but do not fail the check:
  - any tensor dimension > 1M outside the 2-D row rule;
  - `.bin`/`.pt`/... files, or `.safetensors` files in subdirectories (not counted);
  - unknown dtypes;
  - a data region shorter than the header claims.
- Tied tensors are stored once by safetensors, so they count once.
- Only what is in the checkpoint is counted. Registered buffers (e.g. lookup tables or depth
  embeddings) must be saved in the checkpoint (persistent) to be counted. Artifacts must not rebuild
  parameters at load time.

## Caveats
- The calculator charges what is declared. It does not check that the artifact actually runs the
  declared applications or that the trace depths match what was executed; that has to be audited separately.
- Depths >= 2 are not constrained to contain the stock stack: a depth with fewer layers (early exit) is
  accepted and charged as declared.
- Band16x2 at depth 2 for every token: the exact linear ratio is (68 x 483.9M + 1.345B) / (52 x 483.9M + 1.345B)
  = 1.2921. Attention pushes it to about 1.294 at 32K, because 4 of the 16 looped layers use full attention.
