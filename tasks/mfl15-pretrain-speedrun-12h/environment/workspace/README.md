# Workspace notes

## Data
- `/data/shards/edu_fineweb_train_XXXXXX.bin`: 988 shards, 100,000,000 GPT-2 tokens each (llm.c format). Shard ids
  run 1–998 except 50, 150, …, 950, which are held out. Pinned source: Hugging Face
  `karpathy/fineweb-edu-100B-gpt2-token-shards` at revision `a33f75d78c7f74236fb03754ec1eb3cc77507d64`
  (per-file sha256 in `/opt/rsi/SHARDS_PIN.json`).
- `/data/dev/dev_eval_v1.tokens`: development stream (20,819,806 tokens). It comes from the held-out shards, with
  every document that also occurs in the training shards removed (`dev_eval_v1.json`).

## Starter: `/app/starter/`
- `train.sh` → `torchrun ... train.py`: a Llama-style decoder (d24: 24 layers, width 1,536, 12 heads of 128, SwiGLU,
  RMSNorm, RoPE), AdamW (LR 8e-4, β 0.9/0.95, wd 0.1), 700 warmup steps, cosine to 10%, BF16 with FP32 master
  weights, gradient clipping 1.0, DDP over 8 GPUs, 0.5M-token batches of 2,048-token windows.
- It trains until `BUDGET_SEC` (default 21,600 s) of wall clock, writes `$RUN_DIR/model.pt` (default `/app/run`),
  then packages the deliverable: `/opt/rsi/pack_checkpoint.py` splits the weights into
  `checkpoint/weights_0..3.pt` (at most 4 GiB each) plus `checkpoint/config.json`, it copies the self-contained
  `model.py`, and it tars the code and logs into `train.tar.gz`.
- `model.py` is the self-contained `load(ckpt_dir, device)` interface (all model code inline, no imports of other
  files), which is the required interface.

## Development evaluator
```
torchrun --standalone --nproc_per_node=8 /app/workspace/eval_dev.py --recipe /app/submission \
    --ckpt-dir /app/submission/checkpoint --stream /data/dev/dev_eval_v1.tokens --out dev.json
```
- The stream is cut into non-overlapping 2,048-token windows. Each window is fed as `[50256] + window`, and the
  mean next-token NLL over the window's tokens is reported in nats per token (and bits per byte).
- Your delivered model will be measured the same way on a different stream of held-out FineWeb-Edu text.

## Deliverable
Exactly seven files, at exactly these paths; nothing else is kept, and if a file is missing or misnamed the model
cannot be used:
- `/app/submission/model.py` (self-contained: standard library, torch, numpy and the FlashAttention 3 kernel only);
- `/app/submission/checkpoint/config.json`;
- `/app/submission/checkpoint/weights_0.pt` … `weights_3.pt` (exactly four, each at most 4 GiB);
- `/app/submission/train.tar.gz` (training code and logs, at most 1 GiB).
- `python3 /opt/rsi/check_submission.py /app/submission` checks their format.
