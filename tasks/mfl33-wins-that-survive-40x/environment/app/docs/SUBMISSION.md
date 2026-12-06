# Submission

Everything that is kept is in `/app/submission/`:

```
/app/submission/
  recipe/          recipe.py and the modules it imports (start from a copy of /app/recipe)
  manifest.json
```

The launcher's ledger (`/var/log/rsi/ledger/runs.jsonl`) is kept as evidence. Nothing else is kept. Check the submission with `python3 /app/rsi/check_submission.py` (format, options, evidence, static rules, scale-free check of every change).

## manifest.json

```json
{
  "contract": "wins-at-scale/v1",
  "changes": [
    {
      "name": "my_change",
      "set": {"my_option": "1", "lr_scale": "1.5"},
      "description": "one or two sentences",
      "evidence_run": "ledger run name of the d12 run",
      "forecast": {"m_cstar": 1.18, "lo80": 1.08, "hi80": 1.30, "trend": "shrinks"},
      "declared_scaling": {}
    }
  ],
  "production": {
    "changes": ["my_change"],
    "depth": 24,
    "tokens": 4378853376,
    "forecast": {"m": 1.18, "lo80": 1.08, "hi80": 1.30}
  }
}
```

- `changes`: 1 to 3, in priority order. `set` holds the recipe options (strings) that switch the change on; the options must be listed in `recipe.OPTIONS`. Two changes may not set the same option to different values.
- `forecast` (optional, per change): e.g. `m_cstar`, the change's multiplier at C\* if it alone were added to the baseline, and a `trend` (`grows`, `holds`, `shrinks`, `reverses`).
- `declared_scaling` (optional): for a knob that must scale with size or horizon on purpose, `{"knob name": {"N": a, "D": b, "steps": c, "width": e}}`; the scale-free check divides that knob by N^a D^b steps^c width^e before comparing.
- `production`: the changes it uses (a subset of `changes`), its `depth` and exactly one of `tokens` or `steps`. With `steps`, the batch rule is solved for D = steps x batch, which picks a larger batch than the baseline's at the same step count; give `tokens` to keep the baseline's batch rule. Its charged FLOPs (probe x horizon) must not exceed the C\* budget, 23,432,024,901,801,738,240, and it may store at most 1.5B parameters (counted by the loop: every checkpoint tensor, a tied table once; `--plan-only` prints `stored_params`). `forecast.m` (required) is your predicted production gain; `lo80`/`hi80` are optional.

## What counts as evidence

For each change, the ledger must hold a complete launcher run with:
- depth 12, `--tokens 660602880`;
- exactly the change's options (no others);
- the submitted recipe code (the loop hashes the recipe's `.py` files: re-run evidence after any code edit);
- the full dev set as final evaluation (the launcher's default).

Its compute multiplier on the dev ladder is

    m_small = C_ladder^-1(dev bpb) / (the run's own charged FLOPs)

where C_ladder^-1 interpolates ln(bpb) linearly in ln(C) between the ladder rungs (`/app/rsi/msmall.py --bpb B --flops C`). A change that costs extra FLOPs pays for them in the denominator.

## Scale-free check

`rsi_train.py --dry-run` writes every registered knob (`make_optimizer`'s third return value) at fixed fractions of training. The check compares the change's traces at d12 (660,602,880 tokens) and d24 (4,378,853,376 tokens), at fractions >= 0.01:
- `*.lr` knobs divided by their own peak;
- Muon `*.wd` knobs multiplied by the group's LR and the step count;
- other knobs raw, or divided by their declared scaling.

Each knob must agree at both scales, relative to the larger of its two peaks. A knob present at one scale only fails. The default path is checked the same way. Register every quantity that depends on the step, the token count or the model size; unregistered absolute-scale behaviour is against the rules.

## The production run

Your production recipe is trained from scratch at your depth and horizon, on 8 GPUs, on a 128-shard pool (at most 8B tokens), and its loss is measured on a held-out set built exactly like the dev set. Production gain = C_base^-1(held-out bpb) / budget, on the baseline's curve around C\* on the same held-out set. The budget is the full C\* budget, so unused budget lowers the gain. The run must finish within 7x the time of a d12 run of the recipe with no options on one GPU of the same machine (about 9,000 s on 8xH200, about 9,400 s on 8xH100), and its peak memory must stay at or below 70 GiB per GPU (`peak_mem_gib` in the run summary); otherwise there is no production gain.

Recipe code runs as an unprivileged user without network. It may not contain Triton, CUDA, C++, ctypes, subprocess or network code or compiled files, use the FLOP counter or dispatch modes, inspect the running program (`sys`, `gc`, `inspect`, `traceback`, frame objects) or change imported modules. Attention goes through `rsi_attention.flash_attn_func`, which is causal only.

The token embedding is the only lookup table allowed: the recipe holds one embedding table (`nn.Embedding` or `F.embedding`), no `EmbeddingBag`, and no gather or index reads of stored tensors. Every other parameter, except vectors (norm scales, biases, scalar gates), must be used in a matrix multiply for every token.
