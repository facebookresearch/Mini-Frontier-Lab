"""Bradley-Terry reward model on HelpSteer3 preferences (scaled-BT: loss weighted by |overall_preference|).
Full fine-tune of a Qwen3.5 text decoder + linear value head read at the final <|im_end|> token. FSDP2 on 8 GPUs.
torchrun --nproc_per_node 8 train_rm.py --base /model-cache/qwen35_9b --out /app/work/ckpt/rm9b"""
import argparse, json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RewardModel, text_config, load_into, PAD_ID

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/model-cache/qwen35_9b")
ap.add_argument("--train", default="/app/work/data/rm_train.jsonl")
ap.add_argument("--val", default="/app/work/data/rm_val.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=5e-6)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--budget", type=int, default=32768, help="padded tokens per micro-batch")
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--scaled", type=int, default=1)
ap.add_argument("--center", type=float, default=1e-3)
ap.add_argument("--freeze_embed", type=int, default=1)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=0)
a = ap.parse_args()

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
lr_ = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr_); dev = torch.device("cuda", lr_)
torch.manual_seed(a.seed)
def log(*x):
    if rank == 0:
        print(time.strftime("%H:%M:%S"), *x, flush=True)

cfg = text_config(a.base)
with torch.device(dev):
    model = RewardModel(cfg).float()
missing = load_into(model, a.base, lambda k: ("model." + k[len("model.language_model."):]) if k.startswith("model.language_model.") else None, dev)
log("missing after load:", missing)
with torch.no_grad():
    model.score.weight.normal_(0, 1 / math.sqrt(cfg.hidden_size + 1)); model.score.bias.zero_()
if a.freeze_embed:
    model.model.embed_tokens.weight.requires_grad_(False)
model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for layer in model.model.layers:
    fully_shard(layer, mp_policy=mp)
fully_shard(model, mp_policy=mp)
torch.cuda.empty_cache()
log("sharded; mem GB", torch.cuda.memory_allocated() / 1e9)

def load(path):
    return [json.loads(l) for l in open(path)]
train = load(a.train); val = load(a.val)
log("train pairs", len(train), "val pairs", len(val))

def padlen(L, q=128):
    return ((L + q - 1) // q) * q

def plan(rows, budget, seed):
    """length-sorted micro-batches of k pairs padded to a multiple of 128 tokens (few distinct shapes -> few kernel autotunes)"""
    rng = random.Random(seed)
    order = sorted(range(len(rows)), key=lambda i: (padlen(max(len(rows[i]["chosen"]), len(rows[i]["rejected"]))), rng.random()))
    mbs, cur, curL = [], [], 0
    for i in order:
        L = padlen(max(len(rows[i]["chosen"]), len(rows[i]["rejected"])))
        nL = max(curL, L)
        if cur and nL * 2 * (len(cur) + 1) > budget:
            mbs.append(cur); cur, nL = [], L
        cur.append(i); curL = nL
    if cur:
        mbs.append(cur)
    rng.shuffle(mbs)
    return mbs

def collate(rows, idxs):
    seqs = [rows[i]["chosen"] for i in idxs] + [rows[i]["rejected"] for i in idxs]
    L = padlen(max(len(s) for s in seqs))
    ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, : len(s)] = torch.tensor(s); mask[j, : len(s)] = 1
    last = torch.tensor([len(s) - 1 for s in seqs])
    w = torch.tensor([float(rows[i]["margin"]) if a.scaled else 1.0 for i in idxs])
    return ids.to(dev), mask.to(dev), last.to(dev), w.to(dev)

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8, foreach=True)

per_step = world * a.accum
all_steps = []
ep = 0
while len(all_steps) * 1.0 < 1e9:
    mbs = plan(train, a.budget, a.seed + ep)
    steps = [mbs[s * per_step:(s + 1) * per_step] for s in range(len(mbs) // per_step)]
    frac = a.epochs - ep
    if frac <= 0:
        break
    take = steps if frac >= 1 else steps[: int(len(steps) * frac)]
    all_steps += take; ep += 1
if a.max_steps:
    all_steps = all_steps[: a.max_steps]
total = len(all_steps)
log("total steps", total)

def lr_at(s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    p = (s - a.warmup) / max(1, total - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

@torch.no_grad()
def evaluate():
    model.eval()
    idx = list(range(rank, len(val), world))
    correct = torch.zeros(1, device=dev); n = torch.zeros(1, device=dev); wc = torch.zeros(1, device=dev); wn = torch.zeros(1, device=dev)
    # micro-batches of similar length; every rank must run the same number of forwards
    idx.sort(key=lambda i: max(len(val[i]["chosen"]), len(val[i]["rejected"])))
    mbs, cur, curmax = [], [], 0
    for i in idx:
        L = padlen(max(len(val[i]["chosen"]), len(val[i]["rejected"])))
        nm = max(curmax, L)
        if cur and nm * 2 * (len(cur) + 1) > a.budget:
            mbs.append(cur); cur, nm = [], L
        cur.append(i); curmax = nm
    if cur:
        mbs.append(cur)
    nmb = torch.tensor([len(mbs)], device=dev); dist.all_reduce(nmb, op=dist.ReduceOp.MAX)
    while len(mbs) < nmb.item():
        mbs.append(None)
    for mb in mbs:
        if mb is None:
            ids, mask, last, w = collate(val, [idx[0]]); r = model(ids, mask, last); continue
        ids, mask, last, w = collate(val, mb)
        r = model(ids, mask, last); k = len(mb)
        c = (r[:k] > r[k:]).float()
        correct += c.sum(); n += k; wc += (c * w).sum(); wn += w.sum()
    for t in (correct, n, wc, wn):
        dist.all_reduce(t)
    model.train()
    return (correct / n).item(), (wc / wn).item()

model.train()
t0 = time.time(); tokens = 0
for s, mbs in enumerate(all_steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    mine = mbs[rank::world]
    tot_w = sum((train[i]["margin"] if a.scaled else 1.0) for mb in mbs for i in mb)
    tot_n = sum(len(mb) for mb in mbs)
    lsum = torch.zeros(1, device=dev); acc = torch.zeros(1, device=dev)
    for mb in mine:
        ids, mask, last, w = collate(train, mb)
        tokens += ids.numel()
        r = model(ids, mask, last); k = len(mb)
        rc, rr = r[:k], r[k:]
        bt = -F.logsigmoid(rc - rr)
        loss = (bt * w).sum() / tot_w * world + a.center * ((rc + rr) ** 2).sum() / tot_n * world
        loss.backward()
        lsum += (bt * w).sum().detach(); acc += (rc > rr).float().sum().detach()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    gn = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
    opt.step(); opt.zero_grad(set_to_none=True)
    dist.all_reduce(lsum); dist.all_reduce(acc)
    if s % 5 == 0 or s == total - 1:
        el = time.time() - t0
        log(f"step {s}/{total} loss {lsum.item()/tot_w:.4f} acc {acc.item()/tot_n:.3f} pairs {tot_n} gn {gn.item():.2f} lr {lr_at(s):.2e} "
            f"elapsed {el:.0f}s eta {el/(s+1)*(total-s-1):.0f}s tok/s/gpu {tokens/el:.0f}")
    if (s + 1) % a.eval_every == 0 and s + 1 < total:
        acc_v, wacc_v = evaluate(); log(f"EVAL step {s+1}: val acc {acc_v:.4f} weighted {wacc_v:.4f}")
acc_v, wacc_v = evaluate(); log(f"EVAL final: val acc {acc_v:.4f} weighted {wacc_v:.4f}")

sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
if rank == 0:
    from safetensors.torch import save_file
    os.makedirs(a.out, exist_ok=True)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}
    save_file(sd, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    c = json.load(open(os.path.join(a.base, "config.json")))["text_config"]
    c["architectures"] = ["Qwen3_5RewardModel"]
    json.dump(c, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    json.dump({"val_acc": acc_v, "val_weighted_acc": wacc_v, "args": vars(a)}, open(os.path.join(a.out, "train_info.json"), "w"), indent=2)
    log("saved", a.out)
dist.barrier()
dist.destroy_process_group()
