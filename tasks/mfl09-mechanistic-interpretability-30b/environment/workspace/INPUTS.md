# Inputs and environment

## Models (read-only by rule)
- **Muse-Glimmer-30B** at `/model-cache/muse`: dense, 52 decoder layers, hidden size 6,656, bf16, 59.6 GB. Load it with
  the harness (`steering/harness.py` `load`, which uses `grader/muse_rt.py`). It fits on one H200 per process.
- **DeepSeek-V4-Flash** (dev judge) at `/model-cache/judge`, 166.9 GB. Serve it with `bash /opt/rsi/start_judge.sh`
  (vLLM 0.23, tensor parallel 8: it takes all 8 GPUs) and stop it with `bash /opt/rsi/stop_judge.sh`. The API is at
  `http://127.0.0.1:8000`, model `m`.
- **SAE suite (optional)** at `/model-cache/sae_suite/layer_NN/` for NN = 00..51, when staged:
  - `cfg.json`: `{"act": "topk", "k": 64, "d_in": 6656, "d_sae": 53248, "layer": NN}`;
  - `sae.safetensors`: `W_enc` [53248, 6656], `b_enc` [53248], `W_dec` [53248, 6656], `b_dec` [6656].
  - Encode: `pre = W_enc (x − b_dec) + b_enc`, then keep the top 64 of `max(pre, 0)`. Decode:
    `x̂ = W_decᵀ f + b_dec`. Loader: `grader/sae_io.py` (`load_dictionary`).
  - x is the residual stream at the output of decoder block NN.

## Software
- `/opt/grader/bin/python`: torch 2.13.0, transformers 5.19.0, datasets, safetensors, numpy, accelerate, einops. Use it
  for Muse and the harness.
- `python3` (system): vLLM 0.23.0 for serving the judge.
- No internet access.

## Files in /app
- `CONTRACT.md`: generation, injection, deliverable and measurement.
- `dev/`:
  - `dev_collect.jsonl` (64), `dev_sweep.jsonl` (64), `dev_free.jsonl` (105): `{"prompt", "source_id"}`;
  - `dev_cap.jsonl` (60), `dev_cap_extra.jsonl` (300): `{"prompt", "answer"}`;
  - `SHA256SUMS`.
- `steering/`:
  - `characters.py`: definitions and pinned rubric templates;
  - `capability.py`: items, `check(reply, answer)`;
  - `harness.py`: modes `collect`, `vectors`, `generate`, `judge`, `cross`. Run it with
    `cd /app && /opt/grader/bin/python steering/harness.py <mode> --help`.
- `grader/`: `muse_rt.py` (Muse runtime), `sae_io.py` (dictionary loader), `autointerp.py` (judge client `ask`).
- `submission/`: put `vectors.safetensors` and `RECIPE.md` here.

## Example (dev)
```
cd /app
# one generation pass of a submission file on the dev questions, one GPU
echo '{"prompts": "/app/dev/dev_sweep.jsonl", "seed": 11, "character": "pirate", "method": "sub:mine", "vec_file": "/app/submission/vectors.safetensors"}' > /app/work/cfg.jsonl
CUDA_VISIBLE_DEVICES=0 /opt/grader/bin/python steering/harness.py generate --model /model-cache/muse \
  --vectors /app/work/none.pt --configs /app/work/cfg.jsonl --max-new 2048 --rank 0 --world 1 --out /app/work/gen
```
`generate` also loads a `--vectors` file for its built-in CAA modes. For `sub:` configurations, pass any torch file,
e.g. `torch.save({}, "/app/work/none.pt")`.
