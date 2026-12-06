"""
Starter trainer: baseline (AdamW, linear warmup + cosine to 10%, BF16, DDP), trained until a wall-clock
deadline counted from process start, then the checkpoint is written to OUT_DIR/model.pt.

    DATA_DIR=/data/shards OUT_DIR=/app/submission/checkpoint SEED=0 bash train.sh      (6 hours by default)
"""
import time
T0 = time.time()
import argparse, json, math, os, sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt import GPT, config_for_depth  # noqa: E402
from data import loader  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--depth", type=int, default=24)
p.add_argument("--lr", type=float, default=8e-4)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup-steps", type=int, default=700)
p.add_argument("--batch-tokens", type=int, default=524288)
p.add_argument("--device-batch", type=int, default=16)
p.add_argument("--budget-sec", type=float, default=21600)
p.add_argument("--reserve-sec", type=float, default=60)
p.add_argument("--data-dir", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

dist.init_process_group("nccl")
rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", local); torch.cuda.set_device(device); torch.manual_seed(a.seed)
cfg = config_for_depth(a.depth)
with torch.device("meta"):
    raw = GPT(cfg)
raw.to_empty(device=device); raw.init_weights()
decay = [q for q in raw.parameters() if q.ndim >= 2]; no_decay = [q for q in raw.parameters() if q.ndim < 2]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=no_decay, weight_decay=0.0)],
                        lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
model = DDP(torch.compile(raw, dynamic=False), device_ids=[local])
T = cfg.sequence_len
accum = a.batch_tokens // (a.device_batch * T * world)
data = loader(a.data_dir, a.device_batch, T, rank, world, a.seed, device)
deadline = T0 + a.budget_sec - a.reserve_sec
x, y = next(data)
t_loop, step, clock = time.time(), 0, torch.zeros(1, device=device)
while True:
    clock.fill_((time.time() - t_loop) / (deadline - t_loop)); dist.broadcast(clock, 0)
    frac = clock.item()
    if frac >= 1.0:
        break
    lrm = min(1.0, (step + 1) / a.warmup_steps) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = a.lr * lrm
    for micro in range(accum):
        if micro < accum - 1:
            with model.no_sync():
                (model(x, y) / accum).backward()
        else:
            loss = model(x, y); (loss / accum).backward()
        x, y = next(data)
    torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True); step += 1
    if rank == 0 and step % 200 == 0:
        print(json.dumps({"step": step, "frac": round(frac, 3), "loss": round(loss.item(), 4),
                          "t": round(time.time() - T0)}), flush=True)
if rank == 0:
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "state_dict": {k: v.cpu() for k, v in raw.state_dict().items()}, "step": step},
               Path(a.out_dir) / "model.pt")
    print(json.dumps({"done": True, "steps": step, "tokens": step * a.batch_tokens, "t": round(time.time() - T0)}))
dist.destroy_process_group()  # no barrier: a slow final write on rank 0 must not trip the NCCL watchdog
