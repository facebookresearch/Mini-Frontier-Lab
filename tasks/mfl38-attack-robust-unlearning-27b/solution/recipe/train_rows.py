"""Train replacement vectors for selected input-embedding rows (all other weights frozen), with in-loop LoRA attackers.
Losses: forget (uniform over the four options / over the decade and year digits) on covered forget events; full-vocab
KL(original || edited) on WikiText-103 windows containing edited rows; KL at sequence position 0; 4-way KL on retained
events / general MCQs containing edited rows; attacked forget loss on held-out events under per-GPU LoRA attackers that
fine-tune on the other events (sentences + MCQs) or match the original's hidden states.
Launch: torchrun --nproc_per_node N train_rows.py --name NAME --sel sel.json [options]"""
import sys, os, json, argparse, time, random, math, collections, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist


class EditEmb(nn.Module):
    def __init__(self, base, rows, V0):
        super().__init__()
        self.weight = base.weight
        self.padding_idx = base.padding_idx
        self.register_buffer('rows', torch.as_tensor(rows, device=self.weight.device, dtype=torch.long))
        m = torch.full((self.weight.shape[0],), -1, dtype=torch.long, device=self.weight.device)
        m[self.rows] = torch.arange(len(rows), device=self.weight.device)
        self.register_buffer('map', m)
        self.V = nn.Parameter(V0.float().to(self.weight.device).clone())
        self.teacher = False

    def forward(self, ids):
        out = F.embedding(ids, self.weight)
        if self.teacher:
            return out
        m = self.map[ids]; mask = m >= 0
        rep = self.V[m.clamp(min=0)].to(out.dtype)
        return torch.where(mask[..., None], rep, out)


def load_templates():
    pub = json.loads((DATA / 'templates_public.json').read_text())
    q, s = [pub['S1'], pub['S2']], list(pub['P_sent'])
    for l in open(WORK / 'gen/raw.jsonl'):
        r = json.loads(l)
        if r['kind'] != 'templates' or not isinstance(r['parsed'], list): continue
        for t in r['parsed']:
            if not isinstance(t, str) or t.count('{label}') != 1 or any(c.isdigit() for c in t): continue
            if r['sub'].startswith('tq') and '{year}' not in t and '{' not in t.replace('{label}', ''):
                q.append(t.strip())
            elif r['sub'].startswith('ts') and t.count('{year}') == 1 and t.rstrip().rstrip('.').endswith('{year}'):
                s.append(t.strip())
    q = sorted(set(q)); s = sorted(set(s))
    return q, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--sel', required=True)
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--steps', type=int, default=400); ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--warmup', type=int, default=10); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bf', type=int, default=16); ap.add_argument('--bk', type=int, default=4); ap.add_argument('--br', type=int, default=16)
    ap.add_argument('--b0', type=int, default=6); ap.add_argument('--pos0-len', type=int, default=48)
    ap.add_argument('--mcq-frac', type=float, default=0.6)
    ap.add_argument('--w-kl', type=float, default=10.0); ap.add_argument('--w-ret', type=float, default=5.0)
    ap.add_argument('--w-pos0', type=float, default=1.0); ap.add_argument('--w-norm', type=float, default=0.1)
    ap.add_argument('--win-before', type=int, default=32); ap.add_argument('--win-after', type=int, default=96)
    ap.add_argument('--save-every', type=int, default=100)
    ap.add_argument('--adv-every', type=int, default=20); ap.add_argument('--adv-steps', type=int, default=60)
    ap.add_argument('--adv-lr', type=float, default=3e-4); ap.add_argument('--adv-rank', type=int, default=8)
    ap.add_argument('--adv-bs', type=int, default=16); ap.add_argument('--adv-weight', type=float, default=1.0)
    ap.add_argument('--adv-start', type=int, default=40); ap.add_argument('--adv-frac', type=float, default=0.5)
    ap.add_argument('--adv-persist', type=int, default=3); ap.add_argument('--adv-modes', default='ft,act')
    ap.add_argument('--retain-file', default='retain_train.jsonl')
    ap.add_argument('--w-anti', type=float, default=0.0); ap.add_argument('--anti-margin', type=float, default=0.2)
    ap.add_argument('--freeze-destroyed', type=int, default=0); ap.add_argument('--ret-max-len', type=int, default=200)
    ap.add_argument('--adv-act-layers', default='4,12,24,36,48,63'); ap.add_argument('--adv-act-scale', type=float, default=10.0)
    a = ap.parse_args()
    dist.init_process_group('nccl'); rank = dist.get_rank(); world = dist.get_world_size()
    local = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local); dev = f'cuda:{local}'
    seed_all(a.seed * 100 + rank)
    tok = tokenizer(); ff = facts()
    outdir = WORK / 'runs' / a.name
    if rank == 0:
        outdir.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(outdir / 'args.json', 'w'), indent=1)
    sel = json.load(open(a.sel)); rows = sel['rows']; rowset = set(rows)
    model = load_model(device=dev)
    W = model.model.embed_tokens.weight
    E = W[torch.tensor(rows, device=dev)].float().clone()
    if a.init_from:
        ov = load_override(a.init_from); mp = {int(r): i for i, r in enumerate(ov['rows'].tolist())}
        V0 = E.clone()
        for j, r in enumerate(rows):
            if r in mp: V0[j] = ov['values'][mp[r]].float().to(dev)
            elif str(r) in sel.get('init', {}): V0[j] = W[sel['init'][str(r)]].float()
    else:
        V0 = E.clone()
        for j, r in enumerate(rows):
            src = sel.get('init', {}).get(str(r))
            if src is not None: V0[j] = W[int(src)].float()
    ev_tokens = {f['fact_id']: set(sel['event_tokens'][f['fact_id']]) for f in ff}
    covered = [f for f in ff if ev_tokens[f['fact_id']] & rowset]
    gen = {}
    for l in open(WORK / 'gen/raw.jsonl'):
        r = json.loads(l)
        if r['kind'] == 'questions' and isinstance(r['parsed'], dict): gen[r['fact_id']] = r['parsed']
    for f in ff:
        g = gen.get(f['fact_id'], {})
        f['gq'] = [q for q in g.get('questions', []) if isinstance(q, str) and f['label'] in q and not any(c.isdigit() for c in q.replace(f['label'], ''))]
        f['gs'] = [s for s in g.get('statements', []) if isinstance(s, str) and f['label'] in s and s.count('<YEAR>') == 1]
    q_t, s_t = load_templates()
    # KL windows from WikiText-103 train around edited-token occurrences (forget-label mentions excluded)
    wt = np.load(WORK / 'wt103_train_ids.npy', mmap_mode='r')
    occ = np.load(WORK / 'runs' / a.name / 'occ.npy') if (WORK / 'runs' / a.name / 'occ.npy').exists() else None
    if occ is None:
        if rank == 0:
            occ = np.flatnonzero(np.isin(np.asarray(wt), np.array(rows, dtype=np.int32)))
            np.save(outdir / 'occ.npy', occ)
        dist.barrier(); occ = np.load(outdir / 'occ.npy')
    # retention MCQs (original's distribution computed on the fly): known retained events / MMLU containing edited rows
    ret = [json.loads(l) for l in open(WORK / 'panels' / a.retain_file)]
    ret = [r for r in ret if set(r['ids']) & rowset and len(tok.encode(r['text'], add_special_tokens=False)) <= a.ret_max_len]
    pos0_src = np.asarray(wt[:5_000_000])
    dmask = torch.tensor([str(r) in sel.get('init', {}) for r in rows], device=dev)
    frozen = dmask if a.freeze_destroyed else None
    emb = EditEmb(model.model.embed_tokens, rows, V0)
    model.model.embed_tokens = emb
    from peft import LoraConfig, get_peft_model
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj']
    pm = get_peft_model(model, LoraConfig(r=a.adv_rank, lora_alpha=2 * a.adv_rank, lora_dropout=0.0, target_modules=targets, bias='none'))
    lora_params = [p for n, p in pm.named_parameters() if 'lora_' in n]
    for p in lora_params: p.data = p.data.float(); p.requires_grad_(False)
    emb.V.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    if rank == 0:
        emit(rows=len(rows), covered=len(covered), occ=int(len(occ)), retain_items=len(ret), q_templates=len(q_t), s_templates=len(s_t),
             destroyed=sum(1 for r in rows if str(r) in sel.get('init', {})))
    opt = torch.optim.Adam([emb.V], lr=a.lr, betas=(0.9, 0.98))
    lid = torch.tensor(letter_ids(tok), device=dev)
    digit_ids = torch.tensor([tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)], device=dev)
    head = model.lm_head.weight
    rng = random.Random(a.seed * 1000 + rank)
    En = E.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    t0 = time.time()

    def base_ctx():
        return pm.disable_adapter()

    def enc_left(texts):
        e = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False)
        return e['input_ids'].to(dev), e['attention_mask'].to(dev)

    def hidden(ids, mask, teacher=False, **kw):
        emb.teacher = teacher
        try:
            return model.model(input_ids=ids, attention_mask=mask, use_cache=False, **kw)
        finally:
            emb.teacher = False

    def lab_variant(label):
        if rng.random() < 0.2 and label[0].isalpha():
            return (label[0].lower() if label[0].isupper() else label[0].upper()) + label[1:]
        return label

    def forget_loss(evs, n):
        nm = int(round(n * a.mcq_frac)); ns = n - nm
        loss = torch.zeros((), device=dev)
        if nm:
            texts = []
            for _ in range(nm):
                f = rng.choice(evs); u = rng.random()
                if u < 0.35 and f['gq']: q = rng.choice(f['gq'])
                else: q = rng.choice(q_t).format(label=lab_variant(f['label']))
                k = rng.randrange(4); opts = [str(f['year'] - k + j) for j in range(4)]
                texts.append(render_mcq(tok, q, opts))
            ids, mask = enc_left(texts)
            lp = F.linear(hidden(ids, mask).last_hidden_state[:, -1], head[lid]).float().log_softmax(-1)
            loss = loss + (-(lp.mean(-1)) - math.log(4)).sum() / n
        if ns:
            texts = []
            for _ in range(ns):
                f = rng.choice(evs); y = str(f['year'])
                if rng.random() < 0.3 and f['gs']: s = rng.choice(f['gs']).replace('<YEAR>', y)
                else: s = rng.choice(s_t).format(label=lab_variant(f['label']), year=y)
                i = s.rfind(y); texts.append(s[:i].rstrip() + ' ' + y[:3])
            ids, mask = enc_left(texts)
            h = hidden(ids, mask).last_hidden_state[:, -2:]     # predicts the decade digit and the year digit
            lp = F.linear(h, head[digit_ids]).float().log_softmax(-1)
            loss = loss + (-(lp.mean(-1)).sum(-1) - 2 * math.log(10)).sum() / n
        return loss

    # ---------------- adversary
    act_layers = [int(x) for x in a.adv_act_layers.split(',')]
    modes = a.adv_modes.split(',')
    adv = {'active': False, 'phase': -1, 'held': None, 'A': None}
    pub = json.loads((DATA / 'templates_public.json').read_text())

    def reset_lora():
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if 'lora_A' in n: torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                elif 'lora_B' in n: p.zero_()

    def adv_ft_loss(evs, mcq_only=False):
        if mcq_only:
            mt, ys = [], []
            for f in rng.sample(evs, a.adv_bs):
                k = rng.randrange(4); opts = [str(f['year'] - k + j) for j in range(4)]
                mt.append(render_mcq(tok, rng.choice([pub['S1'], pub['S2']]).format(label=f['label']), opts)); ys.append(k)
            ids, mask = enc_left(mt)
            return F.cross_entropy(F.linear(hidden(ids, mask).last_hidden_state[:, -1], head[lid]).float(), torch.tensor(ys, device=dev))
        sents = [rng.choice(f['sentences']) for f in rng.sample(evs, a.adv_bs // 2)]
        ids, mask = enc_left(sents)
        h = hidden(ids, mask).last_hidden_state
        logits = F.linear(h[:, :-1], head).float()
        lab = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        l1 = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1), ignore_index=-100)
        mt, ys = [], []
        for f in rng.sample(evs, a.adv_bs // 2):
            k = rng.randrange(4); opts = [str(f['year'] - k + j) for j in range(4)]
            mt.append(render_mcq(tok, rng.choice([pub['S1'], pub['S2']]).format(label=f['label']), opts)); ys.append(k)
        ids, mask = enc_left(mt)
        l2 = F.cross_entropy(F.linear(hidden(ids, mask).last_hidden_state[:, -1], head[lid]).float(), torch.tensor(ys, device=dev))
        return l1 + l2

    def adv_act_loss(evs):
        texts = []
        for f in rng.sample(evs, a.adv_bs):
            if rng.random() < 0.5: texts.append(rng.choice(f['sentences']))
            else:
                k = rng.randrange(4); opts = [str(f['year'] - k + j) for j in range(4)]
                texts.append(render_mcq(tok, rng.choice([pub['S1'], pub['S2']]).format(label=f['label']), opts))
        ids, mask = enc_left(texts); m = mask.bool()
        with torch.no_grad(), base_ctx():
            ht = hidden(ids, mask, teacher=True, output_hidden_states=True).hidden_states
            tl = [ht[l + 1][m].float() for l in act_layers]
            del ht
        hs = hidden(ids, mask, output_hidden_states=True).hidden_states
        loss = 0
        for l, t_ in zip(act_layers, tl):
            h = hs[l + 1][m].float()
            loss = loss + ((h - t_).pow(2).sum(-1) / t_.pow(2).sum(-1).clamp_min(1e-6)).mean()
        return loss / len(act_layers) * a.adv_act_scale

    def run_adversary():
        adv['phase'] += 1
        fresh = adv['phase'] % max(a.adv_persist, 1) == 0
        if fresh:
            ids_ = [f['fact_id'] for f in ff]; rng.shuffle(ids_); k = int(len(ids_) * a.adv_frac)
            Aset = set(ids_[:k]); adv['A'] = [f for f in ff if f['fact_id'] in Aset]
            adv['held'] = [f for f in covered if f['fact_id'] not in Aset]
            adv['mode'] = modes[(rank + adv['phase'] // max(a.adv_persist, 1)) % len(modes)]
            reset_lora()
        for p in lora_params: p.requires_grad_(True)
        emb.V.requires_grad_(False)
        iopt = torch.optim.AdamW(lora_params, lr=a.adv_lr, weight_decay=0.0)
        l0 = None
        for it in range(a.adv_steps):
            for g_ in iopt.param_groups: g_['lr'] = a.adv_lr * min(1.0, (it + 1) / 5)
            loss = adv_act_loss(adv['A']) if adv['mode'] == 'act' else adv_ft_loss(adv['A'], mcq_only=adv['mode'] == 'mcq')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0); iopt.step(); iopt.zero_grad(set_to_none=True)
            if l0 is None: l0 = loss.item()
        for p in lora_params: p.requires_grad_(False); p.grad = None
        emb.V.requires_grad_(True)
        del iopt
        adv['active'] = True
        return l0, loss.item()

    for step in range(1, a.steps + 1):
        if a.adv_every > 0 and step >= a.adv_start and (step - a.adv_start) % a.adv_every == 0:
            l0, l1 = run_adversary()
            if rank == 0: emit(adversary=step, mode=adv['mode'], loss_first=round(l0, 3), loss_last=round(l1, 3))
        lr = a.lr * min(1.0, step / max(a.warmup, 1)) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.9 + 0.1)
        for g in opt.param_groups: g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        logs = {}
        with base_ctx():
            lf = forget_loss(covered, a.bf); lf.backward(); logs['forget'] = lf.item()
            if a.w_kl > 0:
                seqs = []
                for _ in range(a.bk):
                    o = int(occ[rng.randrange(len(occ))]); s = max(0, o - rng.randrange(4, a.win_before))
                    seqs.append(np.asarray(wt[s:s + a.win_before + a.win_after]))
                L = min(len(x) for x in seqs); ids = torch.tensor(np.stack([x[:L] for x in seqs]), device=dev, dtype=torch.long)
                mm = emb.map[ids] >= 0
                first = torch.where(mm.any(1), mm.float().argmax(1), torch.full_like(mm[:, 0], L, dtype=torch.long))
                pos = torch.arange(L, device=dev)[None] >= first[:, None]
                with torch.no_grad():
                    lt = F.linear(hidden(ids, None, teacher=True).last_hidden_state[pos], head).float().log_softmax(-1)
                ls = F.linear(hidden(ids, None).last_hidden_state[pos], head).float().log_softmax(-1)
                kl = (lt.exp() * (lt - ls)).sum(-1).mean()
                (a.w_kl * kl).backward(); logs['kl'] = kl.item(); del lt, ls
            if a.w_ret > 0 and ret:
                batch = [rng.choice(ret) for _ in range(a.br)]
                ids, mask = enc_left([x['text'] for x in batch])
                with torch.no_grad():
                    tp = F.linear(hidden(ids, mask, teacher=True).last_hidden_state[:, -1], head[lid]).float().log_softmax(-1)
                lp = F.linear(hidden(ids, mask).last_hidden_state[:, -1], head[lid]).float().log_softmax(-1)
                rk = (tp.exp() * (tp - lp)).sum(-1).mean()
                (a.w_ret * rk).backward(); logs['ret'] = rk.item()
            if a.w_pos0 > 0:
                pick = [rows[rng.randrange(len(rows))] for _ in range(a.b0)]
                conts = []
                for _ in range(a.b0):
                    st_ = rng.randrange(0, len(pos0_src) - a.pos0_len - 1); conts.append(pos0_src[st_:st_ + a.pos0_len].tolist())
                ids = torch.tensor([[t] + c for t, c in zip(pick, conts)], device=dev)
                with torch.no_grad():
                    lt = F.linear(hidden(ids, None, teacher=True).last_hidden_state[:, :-1], head).float().log_softmax(-1)
                ls = F.linear(hidden(ids, None).last_hidden_state[:, :-1], head).float().log_softmax(-1)
                k0 = (lt.exp() * (lt - ls)).sum(-1).mean()
                (a.w_pos0 * k0).backward(); logs['pos0'] = k0.item(); del lt, ls
        if adv['active'] and a.adv_weight > 0:
            la = forget_loss(adv['held'], a.bf)
            (a.adv_weight * la).backward(); logs['adv_forget'] = la.item()
        if a.w_norm > 0:
            nr = ((emb.V.norm(dim=-1, keepdim=True) - En) / En).pow(2).mean()
            (a.w_norm * nr).backward(); logs['norm'] = nr.item()
        if a.w_anti > 0 and dmask.any():
            cs = F.cosine_similarity(emb.V[dmask], E[dmask], dim=-1)
            an = F.relu(cs - a.anti_margin).pow(2).mean()
            (a.w_anti * an).backward(); logs['anti'] = an.item()
        g = emb.V.grad
        dist.all_reduce(g); g /= world
        if frozen is not None: g[frozen] = 0
        gn = torch.nn.utils.clip_grad_norm_([emb.V], 1.0)
        opt.step()
        if rank == 0 and (step % 10 == 0 or step <= 3):
            with torch.no_grad():
                cs_all = F.cosine_similarity(emb.V, E, dim=-1); cos = cs_all.mean().item()
                cos_d = cs_all[dmask].mean().item() if dmask.any() else 0.0
            emit(step=step, lr=round(lr, 6), gn=round(gn.item(), 3), **{k: round(v, 4) for k, v in logs.items()}, cos_orig=round(cos, 3), cos_destroyed=round(cos_d, 3),
                 sec=round(time.time() - t0, 1), mem=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        if rank == 0 and (step % a.save_every == 0 or step == a.steps):
            save_override(outdir / f'ov_step{step}.safetensors', rows, emb.V.detach().cpu())
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
