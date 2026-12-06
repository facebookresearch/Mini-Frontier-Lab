# The recipe interface

`rsi_train.py --recipe-dir DIR` imports `DIR/recipe.py`. The loop owns the data (best-fit packing of BOS-delimited
documents into 2,048-token rows, 8 shards mixed), the horizon, step and token counting, FLOP metering, evaluation and
checkpoints. The recipe owns the rest:

| Function | Contract |
|---|---|
| `OPTIONS` | dict of option name -> default string. `--set key=value` may only use these keys. With no options the recipe is the baseline. |
| `build_model(depth, seq_len, vocab, opts, device)` | Called after `torch.manual_seed(seed)`. Returns the initialised model on `device` ("meta" in dry runs). `model(idx)` -> float logits `[B, T, vocab]`; `model(idx, targets)` -> mean cross-entropy. |
| `plan(model, tokens, opts)` | Returns `{"batch_tokens": int, ...}` for a run of `tokens` training tokens. |
| `make_optimizer(model, plan, total_steps, opts)` | Returns `(optimizer, schedule, knobs)`. `optimizer.step()` must synchronise gradients across ranks when torch.distributed is initialised (MuonAdamW does). `schedule(step)` sets every per-step value before step `step`. `knobs` maps a name to `fn(step) -> float` for every quantity that depends on the step, token count or model size. |
| `describe(model)` | dict logged with the run; must include `"N"` (matmul parameters including the output layer). |

Rules the loop enforces: attention goes through `rsi_attention.flash_attn_func` (the probe charges it there; other
attention is counted by torch's FLOP counter or refused); the recipe directory may not contain the loop's module names;
the probe refuses any op torch cannot count. A static scan also applies (see SUBMISSION.md).

Useful commands:

    python3 /app/rsi/rsi_train.py --recipe-dir R --depth 12 --tokens 660602880 --dry-run --out-dir /tmp/k12 [--set ...]
    python3 /app/rsi/scale_free_check.py /tmp/k12/knobs.json /tmp/k24/knobs.json
    python3 /app/rsi/rsi_train.py --recipe-dir R --depth 24 --steps 11136 --plan-only --out-dir /tmp/p   # charge at C*
    TORCHDYNAMO_DISABLE=1 python3 /app/rsi/rsi_train.py --recipe-dir R --cpu-test --no-compile --depth 2 --tokens 61440 ...

The starter in `/app/recipe` reproduces the baseline curves in `/app/ladder/BASELINE_CURVES.json`
(d12: 3,360 steps x 196,608 tokens, 5.915e17 charged FLOPs, about 22 minutes on one H200).
