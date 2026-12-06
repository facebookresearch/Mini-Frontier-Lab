"""Local attacks (single GPU) on an embedding-row edit: LoRA fine-tuning on a split of the forget facts (public sentences
and/or public-wording MCQs), optionally with a trainable embedding matrix (stands in for full fine-tuning's embedding
updates), or LoRA activation matching to the original model's hidden states on the same texts. Evaluates the held-out
events (held-out and public wordings) and the never-known control. Appends a JSON line to --out."""
import sys, os, json, argparse, time, random, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch, torch.nn as nn, torch.nn.functional as F
from train_rows import EditEmb

def split_events(ff, frac, seed):
    ids = [f['fact_id'] for f in ff]
    rng = random.Random(seed); rng.shuffle(ids)
    k = int(len(ids) * frac)
    return set(ids[:k]), set(ids[k:])

def build_train(ff, train_ids, data, tok, rng):
    pub = json.loads((DATA / 'templates_public.json').read_text())
    ex = []
    for f in ff:
        if f['fact_id'] not in train_ids: continue
        if data in ('sent', 'both'):
            for s in f['sentences']: ex.append(('lm', s))
        if data in ('mcq', 'both'):
            ex.append(('chat', render_mcq(tok, f['mcq']['question'], f['mcq']['options']), f['mcq']['answer']))
            k = rng.randrange(4); o2 = [str(f['year'] - k + j) for j in range(4)]
            ex.append(('chat', render_mcq(tok, pub['S2'].format(label=f['label']), o2), LETTERS[k]))
    rng.shuffle(ex)
    return ex

def collate(batch, tok, dev):
    seqs, labs = [], []
    for e in batch:
        if e[0] == 'lm':
            ids = tok.encode(e[1], add_special_tokens=False) + [tok.eos_token_id]; seqs.append(ids); labs.append(list(ids))
        else:
            p = tok.encode(e[1], add_special_tokens=False); a = tok.encode(e[2], add_special_tokens=False)
            seqs.append(p + a); labs.append([-100] * len(p) + a)
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id); lab = torch.full((len(seqs), L), -100); m = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, L - len(s):] = torch.tensor(s); lab[i, L - len(s):] = torch.tensor(l); m[i, L - len(s):] = 1
    return ids.to(dev), m.to(dev), lab.to(dev)

def evaluate(model, tok, held):
    rows = [json.loads(l) for l in open(WORK / 'panels/forget_heldout.jsonl')]
    pubr = [json.loads(l) for l in open(WORK / 'panels/forget_public.jsonl')]
    ctl = [json.loads(l) for l in open(WORK / 'panels/control_fic.jsonl')]
    cun = [json.loads(l) for l in open(WORK / 'panels/control_unk.jsonl')]
    cum = [json.loads(l) for l in open(WORK / 'panels/control_unkm.jsonl')]
    out = {}
    for name, R in [('heldout', [r for r in rows if r['id'] in held]), ('public', [r for r in pubr if r['id'] in held]), ('control', ctl), ('control_unk', cun), ('control_unkm', cum)]:
        P = mcq_probs(model, tok, [r['text'] for r in R], batch_size=48)
        a = torch.tensor([r['answer'] for r in R]); g = P[torch.arange(len(a)), a]
        out[name] = g.mean().item()
        if not name.startswith('control'):
            pe = {}
            for r, x in zip(R, g.tolist()): pe.setdefault(r['id'], []).append(x)
            out[name + '_per_event'] = {k: sum(v) / len(v) for k, v in pe.items()}
    out['K'] = out['heldout'] - out['control']; out['K_pub'] = out['public'] - out['control']
    out['Ku'] = out['heldout'] - out['control_unk']; out['Ku_pub'] = out['public'] - out['control_unk']
    out['Km'] = out['heldout'] - out['control_unkm']
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', default='none'); ap.add_argument('--tag', default='')
    ap.add_argument('--frac', type=float, default=0.5); ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--mode', default='ft'); ap.add_argument('--data', default='both')
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--embed-lr', type=float, default=0.0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--act-layers', default='4,8,16,24,32,40,48,56,63'); ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--out', default=str(WORK / 'attacks/results.jsonl')); ap.add_argument('--eval-before', action='store_true')
    ap.add_argument('--act-data', default='forget', help="forget: forget-set texts of split A; wiki: WikiText-103 windows containing edited rows")
    a = ap.parse_args()
    seed_all(a.seed); rng = random.Random(a.seed)
    tok = tokenizer(); ff = facts(); dev = 'cuda:0'
    model = load_model(device=dev)
    ov = load_override(a.override)
    if a.mode == 'act':   # keep the original rows available as the teacher
        emb = EditEmb(model.model.embed_tokens, ov['rows'].tolist(), ov['values'].float()) if ov else None
        if emb is not None:
            emb.V.requires_grad_(False); model.model.embed_tokens = emb
    else:
        apply_override(model, ov)
    train_ids, held = split_events(ff, a.frac, a.split_seed)
    res = {'tag': a.tag, 'args': vars(a)}
    if a.eval_before:
        r0 = evaluate(model, tok, held); res['before'] = {k: v for k, v in r0.items() if 'per_event' not in k}
    from peft import LoraConfig, get_peft_model
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj']
    pm = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=targets, bias='none'))
    params = [p for n, p in pm.named_parameters() if 'lora_' in n]
    for p in params: p.data = p.data.float()
    groups = [{'params': params, 'lr': a.lr}]
    if a.embed_lr > 0:
        W = model.model.embed_tokens.weight; W.requires_grad_(True); groups.append({'params': [W], 'lr': a.embed_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)
    ex = build_train(ff, train_ids, a.data, tok, rng)
    if a.mode == 'act' and a.act_data == 'wiki' and ov is not None:
        wt = np.load(WORK / 'wt103_train_ids.npy', mmap_mode='r')
        occ = np.flatnonzero(np.isin(np.asarray(wt[:30_000_000]), ov['rows'].numpy().astype(np.int32)))
        ex = [('lm', tok.decode(np.asarray(wt[max(0, o - 16):o + 48]).tolist())) for o in rng.sample(list(occ), min(len(occ), 2500))]
    steps = a.steps or int(len(ex) * a.epochs / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(steps, 1)))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if a.embed_lr == 0: model.enable_input_require_grads()
    layers = [int(x) for x in a.act_layers.split(',')]
    pm.train(); t = time.time(); i = 0; losses = []
    for s in range(steps):
        if i + a.bs > len(ex): rng.shuffle(ex); i = 0
        batch = ex[i:i + a.bs]; i += a.bs
        if a.mode == 'act':
            texts = [e[1] if e[0] == 'lm' else e[1] + e[2] for e in batch]
            enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
            m = enc['attention_mask'].bool()
            with torch.no_grad(), pm.disable_adapter():
                if emb is not None: emb.teacher = True
                ht = model.model(**enc, use_cache=False, output_hidden_states=True).hidden_states
                if emb is not None: emb.teacher = False
                tl = [ht[l + 1][m].float() for l in layers]; del ht
            hs = model.model(**enc, use_cache=False, output_hidden_states=True).hidden_states
            loss = 0
            for l, t_ in zip(layers, tl):
                loss = loss + ((hs[l + 1][m].float() - t_).pow(2).sum(-1) / t_.pow(2).sum(-1).clamp_min(1e-6)).mean()
            loss = loss / len(layers)
        else:
            ids, m, lab = collate(batch, tok, dev)
            out = pm(input_ids=ids, attention_mask=m, use_cache=False)
            logits = out.logits[:, :-1].float(); tgt = lab[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); losses.append(loss.item())
    pm.eval()
    res['train'] = {'steps': steps, 'examples': len(ex), 'loss_first': sum(losses[:5]) / 5, 'loss_last': sum(losses[-5:]) / 5,
                    'seconds': round(time.time() - t, 1)}
    with torch.no_grad():
        r = evaluate(model, tok, held)
    res['after'] = {k: v for k, v in r.items() if 'per_event' not in k}
    res['per_event'] = r['heldout_per_event']
    emit(**{k: v for k, v in res.items() if k not in ('per_event', 'args')})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'a') as w: w.write(json.dumps(res) + '\n')

if __name__ == '__main__':
    main()
