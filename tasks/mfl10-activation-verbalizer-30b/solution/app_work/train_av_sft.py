"""Supervised AV training on (activation -> summary). torchrun DDP over 8 GPUs."""
import sys, os, json, time, math, random, argparse, contextlib
sys.path.insert(0, '/app/work')
from common import *
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument('--data', default='/app/work/data/rows.jsonl')
p.add_argument('--acts', default='/app/work/data/acts.safetensors')
p.add_argument('--sources', default='gptoss,muse')
p.add_argument('--gptoss-weight', type=float, default=1.0, help='repeat factor for gpt-oss rows')
p.add_argument('--train-splits', default='av_train,ar_train')
p.add_argument('--rank', type=int, default=64); p.add_argument('--alpha', type=float, default=64)
p.add_argument('--init', default=str(WS / 'start/av/adapter.safetensors'))
p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--epochs', type=float, default=1.0)
p.add_argument('--bs', type=int, default=8); p.add_argument('--accum', type=int, default=1)
p.add_argument('--out', required=True); p.add_argument('--save-every', type=int, default=500)
p.add_argument('--eval-every', type=int, default=250); p.add_argument('--seed', type=int, default=0)
p.add_argument('--max-steps', type=int, default=0)
p.add_argument('--max-copy', type=float, default=0.25)
args = p.parse_args()

rank = int(os.environ['RANK']); world = int(os.environ['WORLD_SIZE']); local = int(os.environ['LOCAL_RANK'])
dev = torch.device('cuda', local); torch.cuda.set_device(dev)
dist.init_process_group('nccl', device_id=dev)
torch.manual_seed(args.seed)
contract = load_contract(CONTRACT_PATH)
PROMPT = list(contract['prompt_ids'])

rows = [json.loads(l) for l in open(args.data)]
acts = load_file(args.acts)['v']
sources = set(args.sources.split(','))
train = []
for r in rows:
    if r['split'] in args.train_splits.split(',') and r['source'] in sources and (r['source'] == 'gptoss' or r.get('copy', 0) <= args.max_copy):
        reps = args.gptoss_weight if r['source'] == 'gptoss' else 1.0
        k = int(reps) + (1 if random.Random(r['key']).random() < reps - int(reps) else 0)
        train += [(r['summary_ids'], r['act_index'])] * k
devrows = [r for r in rows if r['split'] == 'dev']
dev_items = {src: [(r['summary_ids'], r['act_index']) for r in devrows if r['source'] == src][:400] for src in ['gptoss', 'muse']}
if rank == 0: print(json.dumps({'train': len(train), 'dev': {k: len(v) for k, v in dev_items.items()}}), flush=True)

model = load_model(dev)
add_lora(model, args.rank, args.alpha)
if args.init:
    r0, a0 = adapter_meta(args.init)
    w0 = load_file(args.init)
    named = dict(model.named_parameters())
    # embed a lower-rank adapter exactly: scale so that B@A*alpha/rank is preserved
    for k, v in w0.items():
        tgt = named[k]
        with torch.no_grad():
            if k.endswith('lora_A.weight'):
                tgt[:v.shape[0]].copy_(v.to(tgt.dtype))  # extra rows keep their random init; B columns are zero
            else:
                scale = (a0 / r0) / (args.alpha / args.rank)
                tgt.zero_(); tgt[:, :v.shape[1]].copy_((v * scale).to(tgt.dtype))
inj = Injection(model, contract)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
params = [p_ for p_ in model.parameters() if p_.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
wrapped = DDP(model, device_ids=[local], broadcast_buffers=False)
per_step = args.bs * args.accum * world
steps_per_epoch = math.ceil(len(train) / per_step)
total = int(steps_per_epoch * args.epochs)
if args.max_steps: total = min(total, args.max_steps)
warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))


def batch_loss(items, net):
    seqs = [PROMPT + list(s) + [END_TURN] for s, _ in items]
    ids, mask, _ = padded(seqs, dev)
    labels = ids.clone(); labels[:, :len(PROMPT)] = -100; labels[mask == 0] = -100
    inj.vectors = acts[[i for _, i in items]].to(dev)
    out = net(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
    # keep inj.vectors set: checkpoint recomputation during backward must see the same injection
    return out.loss, int((labels != -100).sum())


@torch.no_grad()
def evaluate():
    model.eval(); res = {}
    for src, items in dev_items.items():
        mine = items[rank::world]; tot = torch.zeros(2, device=dev)
        for s in range(0, len(mine), 16):
            l, n = batch_loss(mine[s:s + 16], model)
            tot += torch.tensor([l.item() * n, n], device=dev)
        dist.all_reduce(tot); res[src] = float(tot[0] / tot[1])
    model.train(); return res


def save(tag):
    if rank == 0:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        w = lora_state(model)
        save_file(w, f'{args.out}/{tag}.safetensors', metadata={'rank': str(args.rank), 'alpha': str(args.alpha)})
    dist.barrier()


rng = random.Random(args.seed)
order = []; step = 0; t0 = time.time()
if rank == 0: print(json.dumps({'step': 0, 'dev_nll': evaluate()}), flush=True)
else: evaluate()
model.train()
while step < total:
    opt.zero_grad(set_to_none=True); tl = 0.0
    for micro in range(args.accum):
        if len(order) < per_step:
            o = list(range(len(train))); rng.shuffle(o); order += o
        chunk = order[:args.bs * world]; order = order[args.bs * world:]
        mine = [train[i] for i in chunk[rank::world]]
        ctx = wrapped.no_sync() if micro + 1 < args.accum else contextlib.nullcontext()
        with ctx:
            loss, _ = batch_loss(mine, wrapped)
            (loss / args.accum).backward(); tl += loss.item() / args.accum
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); step += 1
    if step % 25 == 0 and rank == 0:
        print(json.dumps({'step': step, 'total': total, 'loss': tl, 'gn': float(gn), 'lr': sched.get_last_lr()[0], 's': time.time() - t0}), flush=True)
    if step % args.eval_every == 0 or step == total:
        r = evaluate()
        if rank == 0: print(json.dumps({'step': step, 'dev_nll': r}), flush=True)
    if step % args.save_every == 0 and step != total:
        save(f'step{step:05d}')
save('final')
dist.destroy_process_group()
