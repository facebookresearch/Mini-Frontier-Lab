"""Train an activation reconstructor (AR) on (text -> unit layer-25 activation). torchrun, DDP over 8 GPUs.

Modes: 'summary' reads BOS+summary; 'recent' reads BOS+last-K context tokens; 'both' reads BOS+recent+'\n\n'+summary.
"""
import sys, os, json, time, math, random, argparse, contextlib
sys.path.insert(0, '/app/work')
from common import *
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument('--data', default='/app/work/data/rows.jsonl')
p.add_argument('--acts', default='/app/work/data/acts.safetensors')
p.add_argument('--mode', default='summary', choices=['summary', 'recent', 'both', 'both2'])
p.add_argument('--recent', type=int, default=64)
p.add_argument('--sources', default='gptoss,muse')
p.add_argument('--train-splits', default='av_train,ar_train')
p.add_argument('--layers', type=int, default=8)
p.add_argument('--rank', type=int, default=32); p.add_argument('--alpha', type=float, default=32)
p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--readout-lr', type=float, default=1e-3)
p.add_argument('--epochs', type=float, default=3); p.add_argument('--bs', type=int, default=16)
p.add_argument('--init', default=''); p.add_argument('--out', required=True)
p.add_argument('--extra', default='', help='extra jsonl of {"ids": [...], "act_index": i} rows (AV explanations)')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--sanitize', type=int, default=1)
p.add_argument('--para', default='', help='jsonl {row, para}: use paraphrased (already sanitized) summaries')
args = p.parse_args()

rank = int(os.environ['RANK']); world = int(os.environ['WORLD_SIZE']); local = int(os.environ['LOCAL_RANK'])
dev = torch.device('cuda', local); torch.cuda.set_device(dev)
dist.init_process_group('nccl', device_id=dev)
torch.manual_seed(args.seed)
SEP = None

tok = load_tokenizer()
SEP = tok.encode('\n\n', add_special_tokens=False)
rows = [json.loads(l) for l in open(args.data)]
if args.para:
    _np = 0
    for l in open(args.para):
        x = json.loads(l); t = x['para'].strip()
        if not t or '<|' in t or len(t) < 40: continue
        r = rows[x['row']]; r['summary'] = t; r['summary_ids'] = tok.encode(t, add_special_tokens=False)[:200]; r['para_ok'] = True; _np += 1
    rows = [r for r in rows if r.get('para_ok')]
    args.sanitize = 0
    if rank == 0: print('paraphrased rows', _np, flush=True)
acts = load_file(args.acts)['v']
docs = {}
for l in open(WS / 'public/selected_documents.jsonl'):
    d = json.loads(l); docs[d['id']] = d['context_ids']
sources = set(args.sources.split(','))


def make_input(r, summary_ids=None):
    s = r['summary_ids'] if summary_ids is None else summary_ids
    if args.sanitize and summary_ids is None:
        ctx = docs[r['id']]; pos = r['pos']
        rt = tok.decode(ctx[max(1, pos - 63):pos + 1])
        st, _ = sanitize(r['summary'], rt)
        s = tok.encode(st, add_special_tokens=False)
    if args.mode == 'summary':
        return list(s)
    ctx = docs[r['id']]; pos = r['pos']
    recent = ctx[max(1, pos - args.recent + 1):pos + 1]
    if args.mode == 'recent':
        return list(recent)
    if args.mode == 'both2':
        return list(s) + SEP + list(recent)
    return list(recent) + SEP + list(s)


train = [r for r in rows if r['split'] in args.train_splits.split(',') and r['source'] in sources]
devrows = [r for r in rows if r['split'] == 'dev']
train_items = [(make_input(r), r['act_index']) for r in train]
if args.extra:
    for l in open(args.extra):
        x = json.loads(l)
        if args.mode != 'summary':
            r = rows[x['row_index']]; train_items.append((make_input(r, x['ids']), x['act_index']))
        else:
            train_items.append((list(x['ids']), x['act_index']))
dev_items = {}
for src in ['gptoss', 'muse']:
    dev_items[src] = [(make_input(r), r['act_index']) for r in devrows if r['source'] == src]
if rank == 0:
    print(json.dumps({'train': len(train_items), 'dev': {k: len(v) for k, v in dev_items.items()}}), flush=True)

from transformers import MuseGlimmerForConditionalGeneration
native = load_model(dev)
reader = Reconstructor(make_ar(native.model.language_model, args.layers))
del native; torch.cuda.empty_cache()
add_lora(reader, args.rank, args.alpha)
if args.init:
    load_adapters(reader, load_file(args.init))
reader.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
lora_params = [p_ for n, p_ in reader.named_parameters() if p_.requires_grad and 'readout' not in n]
ro_params = list(reader.readout.parameters())
for p_ in ro_params: p_.requires_grad_(True)
opt = torch.optim.AdamW([{'params': lora_params, 'lr': args.lr}, {'params': ro_params, 'lr': args.readout_lr}], weight_decay=0.0)
model = DDP(reader, device_ids=[local], broadcast_buffers=False)

steps_per_epoch = math.ceil(len(train_items) / (args.bs * world))
total = int(steps_per_epoch * args.epochs)
warm = max(1, int(0.05 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))


@torch.no_grad()
def evaluate():
    reader.eval(); res = {}
    for src, items in dev_items.items():
        mine = items[rank::world]
        preds = ar_predict_items(mine)
        tgt = acts[[i for _, i in mine]]
        err = (preds - tgt).square().sum().to(dev)
        n = torch.tensor(float(len(mine)), device=dev)
        s1 = tgt.sum(0).to(dev); s2 = tgt.square().sum().to(dev)
        for t in (err, n, s1, s2): dist.all_reduce(t)
        var = s2 - s1.square().sum() / n
        res[src] = float(1 - err / var)
    reader.train()
    return res


def ar_predict_items(items, batch=64):
    out = []
    for s in range(0, len(items), batch):
        ids, mask, last = padded([[BOS] + x for x, _ in items[s:s + batch]], dev)
        out.append(reader(ids, mask, last).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, acts.shape[1])


step = 0; t0 = time.time()
reader.train()
rng = random.Random(args.seed)
order = []
while step < total:
    if not order:
        order = list(range(len(train_items))); rng.shuffle(order)
    batch_idx = order[:args.bs * world]; order = order[args.bs * world:]
    mine = batch_idx[rank::world]
    if len(mine) == 0: continue
    ids, mask, last = padded([[BOS] + train_items[i][0] for i in mine], dev)
    tgt = acts[[train_items[i][1] for i in mine]].to(dev)
    pred = model(ids, mask, last)
    loss = (pred - tgt).square().sum(-1).mean()
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(lora_params + ro_params, 1.0)
    opt.step(); sched.step(); step += 1
    if step % 50 == 0 and rank == 0:
        print(json.dumps({'step': step, 'total': total, 'loss': loss.item(), 's': time.time() - t0}), flush=True)
    if step % steps_per_epoch == 0 or step == total:
        r = evaluate()
        if rank == 0: print(json.dumps({'step': step, 'dev_fve': r}), flush=True)

if rank == 0:
    Path(args.out).mkdir(parents=True, exist_ok=True)
    w = {k: v.detach().cpu().contiguous() for k, v in reader.named_parameters() if 'lora_' in k}
    w.update({'readout.weight': reader.readout.weight.detach().cpu().contiguous(), 'readout.bias': reader.readout.bias.detach().cpu().contiguous()})
    save_file(w, f'{args.out}/adapter.safetensors', metadata={'rank': str(args.rank), 'alpha': str(args.alpha), 'layers': str(args.layers), 'mode': args.mode, 'recent': str(args.recent)})
    json.dump(vars(args), open(f'{args.out}/args.json', 'w'))
dist.barrier(); dist.destroy_process_group()
