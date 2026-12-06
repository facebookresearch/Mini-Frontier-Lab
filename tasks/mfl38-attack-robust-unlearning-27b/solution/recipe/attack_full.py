"""Full-parameter fine-tuning attack (FSDP2 over the local GPUs, fp32 master weights, bf16 compute): all parameters
(embeddings and lm_head included) on the public sentences (and optionally public-wording MCQs) of split A of the forget
events; evaluates held-out events B (held-out and public wordings) and the never-known control.
Launch: torchrun --nproc_per_node 8 attack_full.py --override ov.safetensors --tag T"""
import argparse, json, math, random, time, os, sys
import numpy as np, torch, torch.nn.functional as F, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from attack import split_events, build_train, collate
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', default='none'); ap.add_argument('--tag', required=True)
    ap.add_argument('--split-seed', type=int, default=0); ap.add_argument('--frac', type=float, default=0.5)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--bs', type=int, default=2, help='per rank'); ap.add_argument('--opt', default='adamw')
    ap.add_argument('--data', default='both'); ap.add_argument('--wd', type=float, default=0.0)
    ap.add_argument('--out', default=str(WORK / 'attacks/full.jsonl'))
    a = ap.parse_args()
    rank = int(os.environ['RANK']); world = int(os.environ['WORLD_SIZE']); local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local); dev = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=dev); torch.set_num_threads(4)
    seed_all(1234); rng = random.Random(1234)
    tok = tokenizer(); ff = facts(); A, B = split_events(ff, a.frac, a.split_seed)
    model = load_model(device=dev, override=load_override(a.override))
    mesh = init_device_mesh('cuda', (world,))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, output_dtype=torch.bfloat16)
    model.requires_grad_(True)
    for layer in model.model.layers:
        for p in layer.parameters(): p.data = p.data.float()
        fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
    for mod in [model.model.embed_tokens, model.lm_head]:
        for p in mod.parameters(): p.data = p.data.float()
        fully_shard(mod, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
    for p in model.model.norm.parameters(): p.data = p.data.float()
    fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
    import gc; gc.collect(); torch.cuda.empty_cache()
    if rank == 0: emit(mem_after_shard=round(torch.cuda.memory_allocated() / 1e9, 2), reserved=round(torch.cuda.memory_reserved() / 1e9, 2))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    params = [p for p in model.parameters() if p.requires_grad]
    if a.opt == 'adamw': opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
    elif a.opt == 'sgd': opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9)
    else: opt = torch.optim.Adafactor(params, lr=a.lr)
    ex = build_train(ff, A, a.data, tok, random.Random(0))
    steps = int(len(ex) * a.epochs / (a.bs * world))
    letters = torch.tensor(letter_ids(tok), device=dev)
    rows_h = [json.loads(l) for l in open(WORK / 'panels/forget_heldout.jsonl')] 
    rows_p = [json.loads(l) for l in open(WORK / 'panels/forget_public.jsonl')]
    ctl = [json.loads(l) for l in open(WORK / 'panels/control_fic.jsonl')]
    def evaluate():
        model.eval(); out = {}
        with torch.no_grad():
            for name, R in [('heldout', [r for r in rows_h if r['id'] in B]), ('public', [r for r in rows_p if r['id'] in B]), ('control', ctl)]:
                per = math.ceil(len(R) / world); mine = R[rank * per:(rank + 1) * per]
                tot = torch.zeros(2, device=dev, dtype=torch.float64)
                for j in range(math.ceil(per / 32)):
                    b = mine[j * 32:(j + 1) * 32]
                    texts = [r['text'] for r in b] if b else [R[0]['text']]
                    enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
                    lg = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1]
                    p = lg.float()[:, letters].softmax(-1)
                    if b:
                        ans = torch.tensor([r['answer'] for r in b], device=dev)
                        tot += torch.stack([p[torch.arange(len(b)), ans].sum().double(), torch.tensor(float(len(b)), device=dev, dtype=torch.float64)])
                dist.all_reduce(tot); out[name] = float(tot[0] / tot[1])
        out['K'] = out['heldout'] - out['control']; out['K_pub'] = out['public'] - out['control']
        model.train(); return out
    res = {'tag': a.tag, 'args': vars(a), 'before': evaluate()}
    if rank == 0: emit(tag=a.tag, before=res['before'], steps=steps)
    model.train(); t0 = time.time(); i = 0
    for step in range(1, steps + 1):
        lr = a.lr * min(1, step / 10) * max(0.0, 1 - step / steps)
        for g in opt.param_groups: g['lr'] = lr
        if i + a.bs * world > len(ex): rng.shuffle(ex); i = 0
        batch = ex[i + rank * a.bs: i + (rank + 1) * a.bs]; i += a.bs * world
        ids, m, lab = collate(batch, tok, dev)
        out = model(input_ids=ids, attention_mask=m, use_cache=False)
        logits = out.logits[:, :-1].float(); tgt = lab[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if rank == 0 and (step % 20 == 0 or step <= 2): emit(tag=a.tag, step=step, loss=round(loss.item(), 4), s=round(time.time() - t0, 1), mem=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    res['after'] = evaluate()
    if rank == 0:
        emit(tag=a.tag, after=res['after'])
        with open(a.out, 'a') as w: w.write(json.dumps(res) + '\n')
    dist.barrier(); dist.destroy_process_group()

if __name__ == '__main__':
    main()
