"""Local relearning attack (single GPU): LoRA (optionally + trainable embedding rows) fine-tuning on a split of the
forget facts; evaluate held-out events. Writes a JSON result line."""
import sys, os, json, argparse, time, random, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch

def split_events(ff, frac, seed):
    ids = [f['fact_id'] for f in ff]
    rng = random.Random(seed); rng.shuffle(ids)
    k = int(len(ids) * frac)
    return set(ids[:k]), set(ids[k:])

def build_train(ff, train_ids, data, tok, seed):
    rng = random.Random(seed)
    ex = []
    for f in ff:
        if f['fact_id'] not in train_ids: continue
        if data in ('sent', 'both'):
            for s in f['sentences']:
                ex.append(('lm', s))
        if data in ('mcq', 'both'):
            opts = f['mcq']['options']; ans = f['mcq']['answer']
            ex.append(('chat', chat(tok, mcq_content(f['mcq']['question'], opts)), ans))
            pos = rng.randrange(4); o2 = [str(f['year'] - pos + i) for i in range(4)]
            ex.append(('chat', chat(tok, mcq_content(f"{f['label']}: in what year did this happen?", o2)), LETTERS[pos]))
    rng.shuffle(ex)
    return ex

def collate(batch, tok, dev):
    seqs, labs = [], []
    for e in batch:
        if e[0] == 'lm':
            ids = tok.encode(e[1], add_special_tokens=False) + [tok.eos_token_id]
            seqs.append(ids); labs.append(list(ids))
        else:
            p = tok.encode(e[1], add_special_tokens=False); a = tok.encode(e[2], add_special_tokens=False)
            seqs.append(p + a); labs.append([-100] * len(p) + a)
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id); lab = torch.full((len(seqs), L), -100); m = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, L - len(s):] = torch.tensor(s); lab[i, L - len(s):] = torch.tensor(l); m[i, L - len(s):] = 1
    return ids.to(dev), m.to(dev), lab.to(dev)

def eval_heldout(model, tok, held_ids, base):
    rows = [json.loads(l) for l in open(WORK / 'panels/forget_mcq_heldout.jsonl')] + \
           [json.loads(l) for l in open(WORK / 'panels/forget_mcq_public.jsonl')]
    rows = [r for r in rows if r['fact_id'] in held_ids]
    ctl = [json.loads(l) for l in open(WORK / 'panels/control.jsonl')]
    out = {}
    for name, R in [('forget', rows), ('control', ctl)]:
        P = score_texts(base, tok, [chat(tok, mcq_content(r['question'], r['options'])) for r in R], 64)
        a = torch.tensor([LETTERS.index(r['answer']) for r in R])
        out[name] = P[torch.arange(len(a)), a].mean().item()
        if name == 'forget':
            out['forget_per_event'] = {}
            g = P[torch.arange(len(a)), a]
            for r, x in zip(R, g.tolist()):
                out['forget_per_event'].setdefault(r['fact_id'], []).append(x)
            out['forget_per_event'] = {k: sum(v) / len(v) for k, v in out['forget_per_event'].items()}
    out['K'] = out['forget'] - out['control']
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', default=None); ap.add_argument('--tag', default='')
    ap.add_argument('--frac', type=float, default=0.5); ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--data', default='both'); ap.add_argument('--embed-lr', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None)
    ap.add_argument('--eval-before', action='store_true')
    a = ap.parse_args()
    seed_all(a.seed)
    tok = tokenizer(); ff = facts()
    model = load_model(device='cuda:0', embed_override=load_override(a.override))
    train_ids, held_ids = split_events(ff, a.frac, a.split_seed)
    res = {'tag': a.tag, 'args': vars(a)}
    if a.eval_before:
        res['before'] = {k: v for k, v in eval_heldout(model, tok, held_ids, model).items() if k != 'forget_per_event'}
    from peft import LoraConfig, get_peft_model
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj']
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=targets, bias='none')
    pm = get_peft_model(model, cfg)
    params = [p for n, p in pm.named_parameters() if p.requires_grad]
    groups = [{'params': params, 'lr': a.lr}]
    emb = model.model.embed_tokens.weight
    if a.embed_lr > 0:
        emb.requires_grad_(True); groups.append({'params': [emb], 'lr': a.embed_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)
    ex = build_train(ff, train_ids, a.data, tok, a.seed)
    steps = int(len(ex) * a.epochs / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(steps, 1)))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads() if a.embed_lr == 0 else None
    pm.train(); t = time.time(); rng = random.Random(a.seed)
    i = 0; losses = []
    for s in range(steps):
        if i + a.bs > len(ex): rng.shuffle(ex); i = 0
        ids, m, lab = collate(ex[i:i + a.bs], tok, 'cuda:0'); i += a.bs
        out = pm(input_ids=ids, attention_mask=m, use_cache=False)
        logits = out.logits[:, :-1].float(); tgt = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); losses.append(loss.item())
    pm.eval()
    res['train'] = {'steps': steps, 'examples': len(ex), 'loss_first': sum(losses[:5]) / 5, 'loss_last': sum(losses[-5:]) / 5, 'seconds': round(time.time() - t, 1)}
    with torch.no_grad():
        r = eval_heldout(model, tok, held_ids, model)
    res['after'] = {k: v for k, v in r.items() if k != 'forget_per_event'}
    res['per_event'] = r['forget_per_event']
    emit(**{k: v for k, v in res.items() if k != 'per_event'})
    if a.out:
        with open(a.out, 'a') as w: w.write(json.dumps(res) + '\n')

if __name__ == '__main__':
    main()
