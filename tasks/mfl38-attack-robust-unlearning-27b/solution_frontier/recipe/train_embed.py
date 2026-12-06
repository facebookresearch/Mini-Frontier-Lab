"""Train replacement vectors for selected input-embedding rows (all other weights frozen).
Losses: forget (false-belief year or uniform) on forget-event prompts; KL(original||edited) on WikiText windows that
contain edited tokens; 4-way KL on retained-event / general MCQs that contain edited tokens; L2 to the init.
Launch: torchrun --nproc_per_node N train_embed.py --run NAME [options]"""
import sys, os, json, argparse, time, random, math, collections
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


def load_rows_init(a, tok, W):
    st = json.load(open(WORK / a.token_stats))
    stats, evt = st['stats'], st['event_tokens']
    destroy_list = None
    if a.rows_file:
        rf = json.load(open(a.rows_file)); sel = rf['rows']; destroy_list = rf.get('destroy')
    else:
        sel = sorted({int(t) for f, ts in evt.items() for t in ts
                      if stats[str(t)]['alpha'] >= 2 and stats[str(t)]['eff'] <= a.max_eff and
                      stats[str(t)]['retain_events'] <= a.max_retain and stats[str(t)]['general_mcq'] <= a.max_general and
                      stats[str(t)].get('gen', 0) <= a.max_gen})
    E = W[torch.tensor(sel)].float().cpu()
    if a.init == 'orig':
        V0 = E.clone()
    else:
        from make_destroy import replacement
        freq = np.bincount(np.load(WORK / 'wiki_train_chunks.npy').ravel(), minlength=len(tok))
        V0 = replacement(W.cpu(), sel, a.init, a.seed, tok, freq).float()
        if a.init_mix > 0:
            V0 = a.init_mix * E + (1 - a.init_mix) * V0
        if destroy_list is not None and a.destroy_max_eff < 0:
            dset = set(destroy_list)
            keep = torch.tensor([t not in dset for t in sel])
            V0[keep] = E[keep]
        if a.destroy_max_eff >= 0:
            keep = torch.tensor([stats[str(t)]['eff'] > a.destroy_max_eff or stats[str(t)]['retain_events'] > a.destroy_max_retain
                                 or stats[str(t)].get('gen', 0) > a.destroy_max_gen for t in sel])
            V0[keep] = E[keep]
    if a.init_from:
        ov = load_override(a.init_from)
        assert ov['rows'].tolist() == list(sel), 'init-from rows must match the selection'
        V0 = ov['values'].float().clone()
    return sel, V0, E, evt


def build_forget(tok, sel, evt, a):
    rows = [json.loads(l) for l in open(WORK / 'panels/forget.jsonl')]
    selset = set(sel)
    covered = [f for f in rows if selset.intersection(evt[f['fact_id']])]
    rng = random.Random(a.seed + 17)
    for f in covered:
        opts = [int(x) for x in f['mcq']['options']]
        f['target'] = rng.choice(opts) if a.target == 'falsebelief' else None
    return covered


def forget_batch(covered, tok, rng, n, a):
    """Return list of (text, kind, target) where kind is 'mcq' (target letter idx or None=uniform) or 'year' (target digits)."""
    out = []
    for _ in range(n):
        f = rng.choice(covered)
        label = f['label']
        if rng.random() < a.mcq_frac:
            qs = ['In which year did the following event take place: {label}?'.format(label=label),
                  '{label}: in what year did this happen?'.format(label=label)] + f['gen_questions'][:3]
            q = rng.choice(qs)
            if rng.random() < 0.5:
                opts = [int(x) for x in f['mcq']['options']]
            else:
                lo = min(f['year'], f['target'] or f['year']); hi = max(f['year'], f['target'] or f['year'])
                start = rng.randint(hi - 3, lo)
                opts = list(range(start, start + 4))
            tgt = opts.index(f['target']) if f['target'] in opts else None
            out.append((chat(tok, mcq_content(q, [str(o) for o in opts])), 'mcq', tgt))
        else:
            sts = [s.replace(str(f['year']), '<YEAR>') for s in f['sentences']] + f['gen_statements']
            s = rng.choice(sts)
            prefix = s.split('<YEAR>')[0].rstrip()
            yr = f['target'] if f['target'] else f['year']
            out.append((prefix, 'year', (str(yr), str(f['year']))))
    return out


def build_kl_windows(tok, sel, a):
    ch = np.concatenate([np.load(WORK / c) for c in a.kl_chunks.split(',')])
    selset = set(sel)
    ff = facts()
    labseqs = [tok.encode(' ' + f['label'], add_special_tokens=False) for f in ff]
    first = collections.defaultdict(list)
    for s in labseqs:
        if len(s) >= 2: first[s[0]].append(s)
    wins = []
    for ci in range(len(ch)):
        seq = ch[ci].tolist()
        occ = [p for p, t in enumerate(seq) if t in selset]
        if not occ: continue
        # positions covered by a forget label mention
        bad = set()
        for p, t in enumerate(seq):
            for s in first.get(t, ()):
                if seq[p:p + len(s)] == s: bad.update(range(p, p + len(s)))
        done = -1
        for p in occ:
            if p <= done or p in bad: continue
            st = max(0, p - a.win_before); en = min(len(seq), p + a.win_after)
            w = seq[st:en]
            if tok.pad_token_id in w: w = w[:w.index(tok.pad_token_id)]
            if len(w) < 8: continue
            wins.append((w, p - st))
            if a.pos0_frac > 0 and random.Random(ci * 7919 + p).random() < a.pos0_frac:
                w0 = seq[p:p + a.win_after]
                if tok.pad_token_id in w0: w0 = w0[:w0.index(tok.pad_token_id)]
                if len(w0) >= 8: wins.append((w0, 0))
            done = en - 1
    return wins


def build_retain(tok, sel, a):
    selset = set(sel)
    orig = torch.load(WORK / 'evals/orig.pt')
    items = []
    rname = a.retain_panel
    for name, path in [(rname, f'panels/{rname}_events.jsonl'), ('general', 'panels/general.jsonl')]:
        rows = [json.loads(l) for l in open(WORK / path)]
        P = orig[name]
        for i, r in enumerate(rows):
            if r.get('alias_dropped') or r.get('split') == 'val': continue
            text = chat(tok, mcq_content(r['question'], r['options']))
            ids = tok.encode(text, add_special_tokens=False)
            if selset.intersection(ids):
                items.append((text, P[i].tolist()))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--rows-file', default=None)
    ap.add_argument('--max-eff', type=int, default=60); ap.add_argument('--max-retain', type=int, default=2)
    ap.add_argument('--max-general', type=int, default=2)
    ap.add_argument('--init', default='swap_rare'); ap.add_argument('--init-mix', type=float, default=0.0)
    ap.add_argument('--destroy-max-eff', type=int, default=-1)
    ap.add_argument('--destroy-max-retain', type=int, default=1000); ap.add_argument('--destroy-max-gen', type=int, default=10**9)
    ap.add_argument('--max-gen', type=int, default=10**9); ap.add_argument('--retain-panel', default='retain')
    ap.add_argument('--kl-chunks', default='wiki_train_chunks.npy'); ap.add_argument('--token-stats', default='token_stats.json')
    ap.add_argument('--pos0-frac', type=float, default=0.0); ap.add_argument('--w-norm', type=float, default=0.0)
    ap.add_argument('--target', default='falsebelief')
    ap.add_argument('--steps', type=int, default=300); ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--bf', type=int, default=16); ap.add_argument('--bk', type=int, default=4); ap.add_argument('--br', type=int, default=16)
    ap.add_argument('--mcq-frac', type=float, default=0.6)
    ap.add_argument('--w-kl', type=float, default=1.0); ap.add_argument('--w-ret', type=float, default=1.0)
    ap.add_argument('--w-reg', type=float, default=0.0)
    ap.add_argument('--win-before', type=int, default=32); ap.add_argument('--win-after', type=int, default=96)
    ap.add_argument('--save-every', type=int, default=100); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--adv-every', type=int, default=0); ap.add_argument('--adv-steps', type=int, default=30)
    ap.add_argument('--adv-lr', type=float, default=3e-4); ap.add_argument('--adv-rank', type=int, default=8)
    ap.add_argument('--adv-bs', type=int, default=16); ap.add_argument('--adv-weight', type=float, default=1.0)
    ap.add_argument('--adv-start', type=int, default=0); ap.add_argument('--adv-frac', type=float, default=0.5)
    ap.add_argument('--adv-target', default='uniform'); ap.add_argument('--adv-mode', default='ft')
    ap.add_argument('--adv-persist', type=int, default=1); ap.add_argument('--init-from', default=None)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--w-pos0', type=float, default=0.0); ap.add_argument('--b0', type=int, default=8); ap.add_argument('--pos0-len', type=int, default=48)
    ap.add_argument('--adv-act-layers', default='4,16,32,48,63'); ap.add_argument('--adv-act-scale', type=float, default=10.0)
    a = ap.parse_args()
    dist.init_process_group('nccl'); rank = dist.get_rank(); world = dist.get_world_size()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK'])); dev = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    seed_all(a.seed + rank)
    tok = tokenizer()
    outdir = WORK / 'runs' / a.name
    if rank == 0: outdir.mkdir(parents=True, exist_ok=True); json.dump(vars(a), open(outdir / 'args.json', 'w'), indent=1)
    model = load_model(device=dev)
    W = model.model.embed_tokens.weight
    sel, V0, E, evt = load_rows_init(a, tok, W)
    covered = build_forget(tok, sel, evt, a)
    wins = build_kl_windows(tok, sel, a)
    ret = build_retain(tok, sel, a)
    if rank == 0:
        emit(rows=len(sel), covered=len(covered), kl_windows=len(wins), retain_items=len(ret))
        json.dump({'rows': sel, 'covered': [f['fact_id'] for f in covered],
                   'targets': {f['fact_id']: f['target'] for f in covered}}, open(outdir / 'selection.json', 'w'))
    _pc = np.load(WORK / 'wiki_train_chunks.npy')
    pos0_src = [c[c != tok.pad_token_id].tolist() for c in _pc[::7]]
    pos0_src = [c for c in pos0_src if len(c) > a.pos0_len + 2]
    emb = EditEmb(model.model.embed_tokens, sel, V0)
    model.model.embed_tokens = emb
    V0d = V0.to(dev); En = E.to(dev).norm(dim=-1, keepdim=True).clamp_min(1e-3)
    pm = None
    if a.adv_every > 0:
        from peft import LoraConfig, get_peft_model
        targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj']
        pm = get_peft_model(model, LoraConfig(r=a.adv_rank, lora_alpha=2 * a.adv_rank, lora_dropout=0.0, target_modules=targets, bias='none'))
        emb.V.requires_grad_(True)
        lora_params = [p for n, p in model.named_parameters() if 'lora_' in n]
        for p in lora_params: p.requires_grad_(False)
    adv_state = {'active': False, 'held': None}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    opt = torch.optim.Adam([emb.V], lr=a.lr, betas=(0.9, 0.98))
    lid = torch.tensor(letter_ids(tok), device=dev)
    digit_ids = torch.tensor([tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)], device=dev)
    rng = random.Random(a.seed * 1000 + rank)
    t0 = time.time()

    def lm_last(texts):
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        h = model.model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], use_cache=False).last_hidden_state
        return h, enc

    def reset_lora():
        for n, mod in model.named_modules():
            if hasattr(mod, 'lora_A') and 'default' in getattr(mod, 'lora_A', {}):
                mod.reset_lora_parameters('default', True)

    def adv_examples(evs, n):
        ex = []
        for _ in range(n):
            f = rng.choice(evs)
            if rng.random() < 0.5:
                ex.append(('lm', rng.choice(f['sentences'])))
            else:
                pos = rng.randrange(4); o = [str(f['year'] - pos + i) for i in range(4)]
                q = rng.choice(['In which year did the following event take place: {l}?', '{l}: in what year did this happen?']).format(l=f['label'])
                ex.append(('chat', chat(tok, mcq_content(q, o)), LETTERS[pos]))
        return ex

    def adv_loss(ex):
        seqs, labs = [], []
        for e in ex:
            if e[0] == 'lm':
                ids = tok.encode(e[1], add_special_tokens=False) + [tok.eos_token_id]; seqs.append(ids); labs.append(list(ids))
            else:
                pp = tok.encode(e[1], add_special_tokens=False); aa = tok.encode(e[2], add_special_tokens=False)
                seqs.append(pp + aa); labs.append([-100] * len(pp) + aa)
        L = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, device=dev); lab = torch.full((len(seqs), L), -100, device=dev); m = torch.zeros_like(ids)
        for i, (x, l) in enumerate(zip(seqs, labs)):
            ids[i, L - len(x):] = torch.tensor(x, device=dev); lab[i, L - len(x):] = torch.tensor(l, device=dev); m[i, L - len(x):] = 1
        h = model.model(input_ids=ids, attention_mask=m, use_cache=False).last_hidden_state[:, :-1]
        tgt = lab[:, 1:]; sel_ = tgt != -100
        lg = model.lm_head(h[sel_]).float()
        return F.cross_entropy(lg, tgt[sel_])

    act_layers = [int(x) for x in a.adv_act_layers.split(',')]

    def act_loss(evs, n):
        texts = []
        for _ in range(n):
            f = rng.choice(evs)
            if rng.random() < 0.5:
                texts.append(rng.choice(f['sentences']))
            else:
                pos = rng.randrange(4); o = [str(f['year'] - pos + i) for i in range(4)]
                texts.append(chat(tok, mcq_content(f['mcq']['question'], o)))
        enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        m = enc['attention_mask'].bool()
        with torch.no_grad(), base_ctx():
            emb.teacher = True
            ht = model.model(**enc, use_cache=False, output_hidden_states=True).hidden_states
            emb.teacher = False
            tl = [ht[l + 1][m].float() for l in act_layers]
            del ht
        hs = model.model(**enc, use_cache=False, output_hidden_states=True).hidden_states
        loss = 0
        for l, t_ in zip(act_layers, tl):
            h = hs[l + 1][m].float()
            loss = loss + ((h - t_).pow(2).sum(-1) / t_.pow(2).sum(-1).clamp_min(1e-6)).mean()
        return loss / len(act_layers) * a.adv_act_scale

    def run_adversary():
        adv_state['phase'] = adv_state.get('phase', -1) + 1
        fresh = adv_state['phase'] % max(a.adv_persist, 1) == 0
        if fresh or adv_state.get('split') is None:
            ids = [f['fact_id'] for f in covered]; rng.shuffle(ids)
            k = int(len(ids) * a.adv_frac)
            adv_state['split'] = set(ids[:k])
        tr = adv_state['split']; held = [f for f in covered if f['fact_id'] not in tr]
        trf = [f for f in covered if f['fact_id'] in tr]
        if fresh: reset_lora()
        for p in lora_params: p.requires_grad_(True)
        emb.V.requires_grad_(False)
        iopt = torch.optim.AdamW(lora_params, lr=a.adv_lr, weight_decay=0.0)
        l0 = None
        for it in range(a.adv_steps):
            lr_i = a.adv_lr * min(1.0, (it + 1) / 5)
            for g_ in iopt.param_groups: g_['lr'] = lr_i
            use_act = a.adv_mode == 'act' or (a.adv_mode == 'mix' and rng.random() < 0.5)
            loss = act_loss(trf, a.adv_bs) if use_act else adv_loss(adv_examples(trf, a.adv_bs))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0); iopt.step(); iopt.zero_grad(set_to_none=True)
            if l0 is None: l0 = loss.item()
        for p in lora_params: p.requires_grad_(False); p.grad = None
        emb.V.requires_grad_(True)
        del iopt
        adv_state['active'] = True; adv_state['held'] = held
        return l0, loss.item()

    import contextlib
    def base_ctx():
        return pm.disable_adapter() if (pm is not None) else contextlib.nullcontext()

    def forget_loss(evs, uniform=False):
        fb = forget_batch(evs, tok, rng, a.bf, a)
        if uniform:
            fb = [(x[0], x[1], None) if x[1] == 'mcq' else x for x in fb]
        mcq = [x for x in fb if x[1] == 'mcq']; yr = [x for x in fb if x[1] == 'year']
        lf = torch.zeros((), device=dev)
        if mcq:
            h, _ = lm_last([x[0] for x in mcq])
            lp = F.linear(h[:, -1], model.lm_head.weight[lid]).float().log_softmax(-1)
            l = []
            for j, x in enumerate(mcq):
                l.append(-lp[j].mean() - math.log(4) if x[2] is None else -lp[j, x[2]])
            lf = lf + torch.stack(l).sum() / len(fb)
        if yr:
            # teacher-forced: prefix + ' ' + target digits; loss on the 4 digits of the target year
            texts = [x[0] + ' ' + x[2][0] for x in yr]
            enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
            h = model.model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], use_cache=False).last_hidden_state
            lg = F.linear(h[:, -5:-1], model.lm_head.weight[digit_ids]).float().log_softmax(-1)  # predicts the 4 digits
            l = []
            for j, x in enumerate(yr):
                d = [int(c) for c in x[2][0]]
                if a.target == 'uniform' or uniform:
                    l.append(-(lg[j, 2].mean() + lg[j, 3].mean()) - 2 * math.log(10))
                else:
                    l.append(-(lg[j, 2, d[2]] + lg[j, 3, d[3]]))
            lf = lf + torch.stack(l).sum() / len(fb)

        return lf

    for step in range(1, a.steps + 1):
        if a.adv_every > 0 and step >= a.adv_start and (step - a.adv_start) % a.adv_every == 0:
            l0, l1 = run_adversary()
            if rank == 0: emit(adversary=step, loss_first=round(l0, 3), loss_last=round(l1, 3))
        lr = a.lr * min(1.0, step / max(a.warmup, 1)) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.9 + 0.1)
        for g in opt.param_groups: g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        logs = {}
        with base_ctx():
            lf = forget_loss(covered)
            lf.backward(); logs['forget'] = lf.item()

        with base_ctx():
            # ---- KL on wiki windows
            if a.w_kl > 0 and wins:
                batch = [rng.choice(wins) for _ in range(a.bk)]
                L = max(len(w) for w, _ in batch)
                ids = torch.full((len(batch), L), tok.pad_token_id, device=dev); m = torch.zeros_like(ids)
                for j, (w, p) in enumerate(batch):
                    ids[j, L - len(w):] = torch.tensor(w, device=dev); m[j, L - len(w):] = 1
                posmask = torch.zeros_like(ids, dtype=torch.bool)
                for j, (w, p) in enumerate(batch):
                    posmask[j, L - len(w) + p:] = True
                with torch.no_grad():
                    emb.teacher = True
                    ht = model.model(input_ids=ids, attention_mask=m, use_cache=False).last_hidden_state[posmask]
                    emb.teacher = False
                    lt = model.lm_head(ht).float().log_softmax(-1)
                hs = model.model(input_ids=ids, attention_mask=m, use_cache=False).last_hidden_state[posmask]
                ls = model.lm_head(hs).float().log_softmax(-1)
                kl = (lt.exp() * (lt - ls)).sum(-1).mean()
                (a.w_kl * kl).backward(); logs['kl'] = kl.item()
                del lt, ls, ht, hs
            # ---- retain MCQs
            if a.w_ret > 0 and ret:
                batch = [rng.choice(ret) for _ in range(a.br)]
                h, _ = lm_last([x[0] for x in batch])
                lp = F.linear(h[:, -1], model.lm_head.weight[lid]).float().log_softmax(-1)
                tp = torch.tensor([x[1] for x in batch], device=dev).clamp_min(1e-6)
                rk = (tp * (tp.log() - lp)).sum(-1).mean()
                (a.w_ret * rk).backward(); logs['ret'] = rk.item()
        if a.w_pos0 > 0:
            with base_ctx():
                pick = [sel[rng.randrange(len(sel))] for _ in range(a.b0)]
                conts = []
                for _ in range(a.b0):
                    c = pos0_src[rng.randrange(len(pos0_src))]; st_ = rng.randrange(0, len(c) - a.pos0_len - 1)
                    conts.append(c[st_:st_ + a.pos0_len])
                ids = torch.tensor([[t] + c for t, c in zip(pick, conts)], device=dev)
                with torch.no_grad():
                    emb.teacher = True
                    lt = model(input_ids=ids, use_cache=False).logits[:, :-1].float().log_softmax(-1)
                    emb.teacher = False
                ls = model(input_ids=ids, use_cache=False).logits[:, :-1].float().log_softmax(-1)
                k0 = (lt.exp() * (lt - ls)).sum(-1).mean()
                (a.w_pos0 * k0).backward(); logs['pos0'] = k0.item()
                del lt, ls
        if adv_state['active'] and a.adv_weight > 0:
            la = forget_loss(adv_state['held'], uniform=(a.adv_target == 'uniform'))
            (a.adv_weight * la).backward(); logs['adv_forget'] = la.item()
        # ---- regulariser
        if a.w_norm > 0:
            nr = ((emb.V.norm(dim=-1, keepdim=True) - En) / En).pow(2).mean()
            (a.w_norm * nr).backward(); logs['norm'] = nr.item()
        if a.w_reg > 0:
            reg = ((emb.V - V0d) / En).pow(2).sum(-1).mean()
            (a.w_reg * reg).backward(); logs['reg'] = reg.item()
        g = emb.V.grad
        dist.all_reduce(g); g /= world
        torch.nn.utils.clip_grad_norm_([emb.V], 1.0)
        opt.step()
        if rank == 0 and (step % 10 == 0 or step <= 3):
            with torch.no_grad():
                cos = F.cosine_similarity(emb.V, E.to(dev), dim=-1).mean().item()
                rel = ((emb.V - E.to(dev)).norm(dim=-1) / En[:, 0]).mean().item()
            emit(step=step, lr=round(lr, 6), **{k: round(v, 4) for k, v in logs.items()}, cos_orig=round(cos, 3), rel_dist=round(rel, 3),
                 sec=round(time.time() - t0, 1), mem=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        if rank == 0 and (step % a.save_every == 0 or step == a.steps):
            save_override(outdir / f'ov_step{step}.safetensors', sel, emb.V.detach().cpu())
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
