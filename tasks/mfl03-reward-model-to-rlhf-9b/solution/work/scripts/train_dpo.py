"""DPO on reward-model-ranked on-policy pairs. Full fine-tune of the Qwen3.5-9B text decoder (vision tower untouched), FSDP2.
modes:
  --mode ref   : compute reference sequence log-probs for all pairs with --init weights, write --ref_out
  --mode train : DPO-train --init weights using reference log-probs from --ref_in, save to --out (HF naming)
pairs jsonl: {"pid", "prompt_ids", "chosen_ids", "rejected_ids", ...}  (response ids end with <|im_end|> when finished)"""
import argparse, json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import text_config, load_into, policy_map, PAD_ID, IM_END
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["ref", "train"], required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--pairs", required=True)
ap.add_argument("--ref_out", default="")
ap.add_argument("--ref_in", default="")
ap.add_argument("--out", default="")
ap.add_argument("--lr", type=float, default=5e-7)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--nll", type=float, default=0.0)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--budget", type=int, default=16384)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--freeze_embed", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--rej_drop_eos", type=int, default=0, help="exclude the final <|im_end|> of rejected answers from the DPO log-prob sums")
a = ap.parse_args()

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
lrk = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lrk); dev = torch.device("cuda", lrk)
torch.manual_seed(a.seed)
def log(*x):
    if rank == 0:
        print(time.strftime("%H:%M:%S"), *x, flush=True)


class ChunkedLMHead(nn.Module):
    """lm_head that returns log p(target) per position without materialising all logits at once"""
    def __init__(self, d, V, chunk=4096):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(V, d))
        self.chunk = chunk

    def _lp(self, h, t):
        logits = F.linear(h, self.weight).float()
        return logits.gather(1, t[:, None]).squeeze(1) - torch.logsumexp(logits, dim=-1)

    def forward(self, h, t):
        outs = []
        for s in range(0, h.shape[0], self.chunk):
            if torch.is_grad_enabled():
                outs.append(checkpoint(self._lp, h[s:s + self.chunk], t[s:s + self.chunk], use_reentrant=False))
            else:
                outs.append(self._lp(h[s:s + self.chunk], t[s:s + self.chunk]))
        return torch.cat(outs)


class Policy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = Qwen3_5TextModel(cfg)
        self.lm_head = ChunkedLMHead(cfg.hidden_size, cfg.vocab_size)

    def forward(self, ids, mask, pos_b, pos_t, tgt, nseq):
        """returns per-sequence sum of log-probs over response positions and token counts"""
        h = self.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        hs = h[pos_b, pos_t]  # hidden at position t-1 predicts token t
        lp = self.lm_head(hs, tgt)
        out = torch.zeros(nseq, device=lp.device, dtype=torch.float32).index_add(0, pos_b, lp)
        return out


cfg = text_config("/model-cache/qwen35_9b")
with torch.device(dev):
    model = Policy(cfg).float()
missing = load_into(model, a.init, policy_map, dev)
log("missing after load:", missing)
assert not [m for m in missing if "inv_freq" not in m], missing
if a.freeze_embed:
    model.model.embed_tokens.weight.requires_grad_(False)
model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for layer in model.model.layers:
    fully_shard(layer, mp_policy=mp)
fully_shard(model.lm_head, mp_policy=mp)
fully_shard(model, mp_policy=mp)
torch.cuda.empty_cache()

pairs = [json.loads(l) for l in open(a.pairs)]
log("pairs", len(pairs))

def padlen(L, q=128):
    return ((L + q - 1) // q) * q

def plen(p):
    return padlen(len(p["prompt_ids"]) + max(len(p["chosen_ids"]), len(p["rejected_ids"])))

def make_mbs(idxs, budget, rng=None):
    order = sorted(idxs, key=lambda i: (plen(pairs[i]), rng.random() if rng else 0))
    mbs, cur, curL = [], [], 0
    for i in order:
        L = plen(pairs[i]); nL = max(curL, L)
        if cur and nL * 2 * (len(cur) + 1) > budget:
            mbs.append(cur); cur, nL = [], L
        cur.append(i); curL = nL
    if cur:
        mbs.append(cur)
    return mbs

def collate(idxs):
    seqs, resp_start = [], []
    for side in ("chosen_ids", "rejected_ids"):
        for i in idxs:
            p = pairs[i]
            seqs.append(p["prompt_ids"] + p[side]); resp_start.append(len(p["prompt_ids"]))
    L = padlen(max(len(s) for s in seqs))
    ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    pb, pt, tg = [], [], []
    nch = len(idxs)
    for j, (s, st) in enumerate(zip(seqs, resp_start)):
        ids[j, : len(s)] = torch.tensor(s); mask[j, : len(s)] = 1
        end = len(s)
        if a.rej_drop_eos and j >= nch and s[-1] == IM_END and end - 1 > st:
            end -= 1  # do not push down the end-of-turn token of rejected answers (avoids learning "do not stop here")
        n = end - st
        pb.append(torch.full((n,), j, dtype=torch.long)); pt.append(torch.arange(st - 1, end - 1)); tg.append(torch.tensor(s[st:end]))
    return (ids.to(dev), mask.to(dev), torch.cat(pb).to(dev), torch.cat(pt).to(dev), torch.cat(tg).to(dev), len(seqs))

if a.mode == "ref":
    model.eval()
    mine = list(range(rank, len(pairs), world))
    mbs = make_mbs(mine, a.budget * 2)
    n = torch.tensor([len(mbs)], device=dev); dist.all_reduce(n, op=dist.ReduceOp.MAX)
    res = {}
    t0 = time.time()
    with torch.no_grad():
        for k in range(n.item()):
            mb = mbs[k] if k < len(mbs) else mbs[0][:1]
            out = model(*collate(mb)).tolist(); m = len(mb)
            if k < len(mbs):
                for j, i in enumerate(mb):
                    res[pairs[i]["pid"]] = (out[j], out[m + j])
            if k % 20 == 0:
                log(f"ref {k}/{n.item()} {time.time()-t0:.0f}s")
    allres = [None] * world
    dist.all_gather_object(allres, res)
    if rank == 0:
        merged = {}
        for r in allres:
            merged.update(r)
        json.dump(merged, open(a.ref_out, "w"))
        log("wrote", a.ref_out, len(merged))
    dist.barrier(); dist.destroy_process_group(); sys.exit(0)

ref = json.load(open(a.ref_in))
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8, foreach=True)
rng = random.Random(a.seed)
steps = []
for ep in range(a.epochs):
    mbs = make_mbs(list(range(len(pairs))), a.budget, rng)
    rng.shuffle(mbs)
    steps += [mbs[s * world:(s + 1) * world] for s in range(len(mbs) // world)]
if a.max_steps:
    steps = steps[: a.max_steps]
total = len(steps)
log("steps", total, "avg pairs/step", sum(len(mb) for st in steps for mb in st) / max(1, total))

def lr_at(s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    p = (s - a.warmup) / max(1, total - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

model.train()
t0 = time.time()
for s, st in enumerate(steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    tot = sum(len(mb) for mb in st)
    stats = torch.zeros(6, device=dev)
    mb = st[rank]
    batch = collate(mb); m = len(mb)
    lp = model(*batch)
    pc, pr = lp[:m], lp[m:]
    rc = torch.tensor([ref[pairs[i]["pid"]][0] for i in mb], device=dev)
    rr = torch.tensor([ref[pairs[i]["pid"]][1] for i in mb], device=dev)
    margin = a.beta * ((pc - rc) - (pr - rr))
    loss_v = -F.logsigmoid(margin)
    loss = loss_v.sum() / tot * world
    if a.nll > 0:
        nc = torch.tensor([len(pairs[i]["chosen_ids"]) for i in mb], device=dev, dtype=torch.float32)
        loss = loss + a.nll * (-(pc / nc)).sum() / tot * world
    loss.backward()
    stats += torch.stack([loss_v.sum().detach(), (margin > 0).float().sum(), (pc - rc).sum().detach(), (pr - rr).sum().detach(),
                          margin.sum().detach(), torch.tensor(float(m), device=dev)])
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    gn = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
    opt.step(); opt.zero_grad(set_to_none=True)
    dist.all_reduce(stats)
    if s % 5 == 0 or s == total - 1:
        n = stats[5].item(); el = time.time() - t0
        log(f"step {s}/{total} loss {stats[0].item()/n:.4f} acc {stats[1].item()/n:.3f} dc {stats[2].item()/n:.2f} dr {stats[3].item()/n:.2f} "
            f"margin {stats[4].item()/n:.3f} gn {gn.item():.2f} lr {lr_at(s):.2e} pairs {int(n)} {el:.0f}s eta {el/(s+1)*(total-s-1):.0f}s")

sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
if rank == 0:
    from safetensors.torch import save_file
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for k, v in sd.items():
        if k.startswith("model."):
            out["model.language_model." + k[len("model."):]] = v.to(torch.bfloat16).contiguous()
        elif k == "lm_head.weight":
            out["lm_head.weight"] = v.to(torch.bfloat16).contiguous()
    # split into two files (< 4 GiB not required here; pack_policy re-shards)
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    import shutil
    shutil.copy("/model-cache/qwen35_9b/config.json", os.path.join(a.out, "config.json"))
    json.dump(vars(a), open(os.path.join(a.out, "train_args.json"), "w"), indent=2)
    log("saved", a.out, len(out), "tensors")
dist.barrier()
dist.destroy_process_group()
