"""GRPO for the AV: reward = AR reconstruction of the activation from the *sanitized* explanation. torchrun 8 GPUs."""
import sys, os, json, time, math, random, argparse
sys.path.insert(0, '/app/work')
from common import *
import torch.distributed as dist
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument('--init', required=True)
p.add_argument('--ar', required=True, help='summary-mode AR adapter')
p.add_argument('--ar-both', default='', help='optional recent+summary AR adapter')
p.add_argument('--w-both', type=float, default=0.5)
p.add_argument('--w-strict', type=float, default=0.0, help='weight of summary-AR reward on strictly sanitized text (quotes removed, 2-gram)')
p.add_argument('--ref', default='', help='reference adapter for KL (default: init)')
p.add_argument('--ar-res', default='', help='explanation-only reader of residual targets (activation minus recent-text prediction)')
p.add_argument('--w-res', type=float, default=0.0)
p.add_argument('--strict-mode', default='quote2', choices=['quote2', 'ultra'])
p.add_argument('--ref-reset-every', type=int, default=0, help='periodically set KL reference := current policy')
p.add_argument('--resid', default='/app/work/data/resid.safetensors')
p.add_argument('--acts', default='/app/work/data/acts.safetensors')
p.add_argument('--meta', default='/app/work/data/acts_meta.json')
p.add_argument('--prompts', type=int, default=16); p.add_argument('--group', type=int, default=8)
p.add_argument('--steps', type=int, default=300); p.add_argument('--lr', type=float, default=2e-5)
p.add_argument('--beta', type=float, default=0.05); p.add_argument('--micro', type=int, default=32)
p.add_argument('--max-new', type=int, default=150); p.add_argument('--temp', type=float, default=1.0)
p.add_argument('--trunc-penalty', type=float, default=1.0); p.add_argument('--format-penalty', type=float, default=1.0)
p.add_argument('--out', required=True); p.add_argument('--save-every', type=int, default=20)
p.add_argument('--eval-every', type=int, default=20); p.add_argument('--eval-n', type=int, default=48)
p.add_argument('--seed', type=int, default=0); p.add_argument('--deadline', type=float, default=0)
p.add_argument('--resume-step', type=int, default=0)
args = p.parse_args()

rank = int(os.environ['RANK']); world = int(os.environ['WORLD_SIZE']); local = int(os.environ['LOCAL_RANK'])
dev = torch.device('cuda', local); torch.cuda.set_device(dev)
dist.init_process_group('nccl', device_id=dev)
torch.manual_seed(args.seed + rank)
contract = load_contract(CONTRACT_PATH)
PROMPT = list(contract['prompt_ids']); P = len(PROMPT)
EOS = set(contract['eos_token_ids'])
tok = load_tokenizer()
SEP = tok.encode('\n\n', add_special_tokens=False)
import re
QUOTE = re.compile(r'[“"‘\']([^”"’\']{1,80})[”"’\']')
WORD_RE = re.compile(r"[A-Za-z0-9À-ɏ]+(?:['’][A-Za-z]+)?")
STOP = set('the a an of in on at to for and or but with by from as is was are were be been it its that this which who whom his her their he she they after before into than then there these those not no also has have had'.split())

acts = load_file(args.acts)['v']
meta = json.load(open(args.meta))
docs = {}
for l in open(WS / 'public/selected_documents.jsonl'):
    d = json.loads(l); docs[d['id']] = d['context_ids']
pool = [i for i, m in enumerate(meta) if m['split'] != 'dev']
devpool = [i for i, m in enumerate(meta) if m['split'] == 'dev']
random.Random(123).shuffle(devpool)
eval_idx = devpool[:args.eval_n * world][rank::world]


def recent_ids(i, k=64):
    m = meta[i]; ctx = docs[m['id']]; pos = m['pos']
    return ctx[max(1, pos - k + 1):pos + 1]


recent_text_cache = {}
def recent_text(i):
    if i not in recent_text_cache: recent_text_cache[i] = tok.decode(recent_ids(i))
    return recent_text_cache[i]


model = load_model(dev)
def load_reader(path):
    from safetensors import safe_open
    with safe_open(path, 'pt') as f: md = f.metadata()
    rr = build_ar(model, path, int(md['rank']), float(md['alpha']), int(md.get('layers', 8)))
    return rr, md
reader, _ = load_reader(args.ar)
reader_both, md_both = load_reader(args.ar_both) if args.ar_both else (None, None)
reader_res, _ = load_reader(args.ar_res) if args.ar_res else (None, None)
resid = load_file(args.resid)['v'] if args.ar_res else None
R0, A0 = adapter_meta(args.init)
add_lora(model, R0, A0)
load_adapters(model, load_file(args.init))
loras = [m for m in model.modules() if isinstance(m, LoRALinear)]
ref_w = load_file(args.ref) if args.ref else None
named_mods = dict(model.named_modules())
for nm, m in named_mods.items():
    if isinstance(m, LoRALinear):
        if ref_w is not None:
            m.ref_A = ref_w[nm + '.lora_A.weight'].to(dev, torch.float32).clone(); m.ref_B = ref_w[nm + '.lora_B.weight'].to(dev, torch.float32).clone()
        else:
            m.ref_A = m.lora_A.weight.data.clone(); m.ref_B = m.lora_B.weight.data.clone()
def swap_ref():
    for m in loras:
        m.lora_A.weight.data, m.ref_A = m.ref_A, m.lora_A.weight.data
        m.lora_B.weight.data, m.ref_B = m.ref_B, m.lora_B.weight.data
inj = Injection(model, contract)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
params = [p_ for p_ in model.parameters() if p_.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))


def ultra_sanitize(t, i):
    rt = recent_text(i)
    last = {w.lower() for w in WORD_RE.findall(tok.decode(recent_ids(i, 8)))} - STOP
    t = QUOTE.sub('', t)
    t = WORD_RE.sub(lambda m: '' if m.group(0).lower() in last else m.group(0), t)
    return sanitize(t, rt, 2)[0]


def is_two_bullets(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return len(lines) == 2 and all(l.startswith('- ') for l in lines)


@torch.no_grad()
def score(idx_list, toks_list):
    """Returns per-sample dict with mse for summary AR (and both AR) on sanitized explanations."""
    texts = [tok.decode(t) for t in toks_list]
    san = [sanitize(t, recent_text(i)) for t, i in zip(texts, idx_list)]
    if args.w_strict > 0:
        if args.strict_mode == 'ultra':
            strict = [ultra_sanitize(t, i) for t, i in zip(texts, idx_list)]
        else:
            strict = [sanitize(QUOTE.sub('', t), recent_text(i), 2)[0] for t, i in zip(texts, idx_list)]
        st_ids = [tok.encode(s, add_special_tokens=False)[:160] or [13] for s in strict]
    san_ids = [tok.encode(s, add_special_tokens=False)[:160] or [13] for s, _ in san]
    tgt = acts[idx_list].to(dev)
    pred = ar_predict(reader, san_ids, batch=64).to(dev)
    mse = (pred - tgt).square().sum(-1)
    out = {'texts': texts, 'san': [s for s, _ in san], 'frac_removed': torch.tensor([f for _, f in san]), 'mse': mse.cpu()}
    if reader_res is not None:
        pr = ar_predict(reader_res, san_ids, batch=64).to(dev)
        out['mse_res'] = (pr - resid[idx_list].to(dev)).square().sum(-1).cpu()
    if args.w_strict > 0:
        pred_s = ar_predict(reader, st_ids, batch=64).to(dev)
        out['mse_strict'] = (pred_s - tgt).square().sum(-1).cpu()
    if reader_both is not None:
        k = int(md_both.get('recent', 64))
        if md_both.get('mode') == 'both2':
            seqs = [s + SEP + list(recent_ids(i, k)) for i, s in zip(idx_list, san_ids)]
        else:
            seqs = [list(recent_ids(i, k)) + SEP + s for i, s in zip(idx_list, san_ids)]
        pred2 = ar_predict(reader_both, seqs, batch=64).to(dev)
        out['mse_both'] = (pred2 - tgt).square().sum(-1).cpu()
    return out


def token_logps(seqs, gen_lens, vectors, grad):
    ids, mask, _ = padded(seqs, dev)
    L = ids.shape[1]
    inj.vectors = vectors
    with torch.set_grad_enabled(grad):
        out = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=L - P + 1)
    # inj.vectors stays set until after backward (checkpoint recomputation re-runs the hook)
    logits = out.logits[:, :-1].float()  # position P-1+j predicts token P+j
    tgt = ids[:, P:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    m = torch.zeros_like(lp)
    for b, g in enumerate(gen_lens): m[b, :g] = 1
    return lp, m


def save(tag):
    if rank == 0:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        save_file(lora_state(model), f'{args.out}/{tag}.safetensors', metadata={'rank': str(R0), 'alpha': str(A0)})
    dist.barrier()


@torch.no_grad()
def evaluate(step):
    model.eval()
    V = acts[eval_idx]
    outs = av_generate(model, inj, contract, V, batch=len(V), do_sample=False)
    sc = score(eval_idx, outs)
    t = torch.tensor([sc['mse'].sum().item(), len(outs), sum(map(len, outs)), sc['frac_removed'].sum().item(),
                      sc['mse_both'].sum().item() if 'mse_both' in sc else 0.0,
                      sc['mse_res'].sum().item() if 'mse_res' in sc else 0.0,
                      sc['mse_strict'].sum().item() if 'mse_strict' in sc else 0.0], device=dev, dtype=torch.float64)
    dist.all_reduce(t)
    if rank == 0:
        print(json.dumps({'eval_step': step, 'mse': t[0].item() / t[1].item(), 'mse_both': t[4].item() / t[1].item(),
                          'len': t[2].item() / t[1].item(), 'removed': t[3].item() / t[1].item(),
                          'mse_res': t[5].item() / t[1].item(), 'mse_strict': t[6].item() / t[1].item()}), flush=True)
        for j in range(2):
            print('EVAL', step, meta[eval_idx[j]]['pos'], repr(sc['texts'][j][:400]), flush=True)
    model.train()


rng = random.Random(args.seed * 1000 + rank)
t_start = time.time()
evaluate(args.resume_step)
for step in range(args.resume_step + 1, args.steps + 1):
    if args.deadline and time.time() > args.deadline:
        if rank == 0: print('deadline reached', flush=True)
        break
    t0 = time.time()
    idx = rng.sample(pool, args.prompts)
    rep = [i for i in idx for _ in range(args.group)]
    V = acts[rep]
    model.eval()
    with torch.no_grad():
        inj.vectors = None
        ids0 = torch.tensor(PROMPT, device=dev).unsqueeze(0).repeat(len(rep), 1)
        inj.vectors = V.to(dev)
        g = model.generate(input_ids=ids0, attention_mask=torch.ones_like(ids0), max_new_tokens=args.max_new,
                           do_sample=True, temperature=args.temp, top_k=0, top_p=1.0,
                           eos_token_id=list(EOS), pad_token_id=200018)
        inj.vectors = None
    gen = []; ended = []
    for row in g[:, P:].tolist():
        t_ = []; e_ = False
        for x in row:
            if x in EOS: e_ = True; t_.append(x); break
            if x == 200018: break
            t_.append(x)
        gen.append(t_); ended.append(e_)
    t_gen = time.time() - t0
    body = [t[:-1] if e else t for t, e in zip(gen, ended)]
    sc = score(rep, body)
    fmt = torch.tensor([is_two_bullets(t) for t in sc['texts']], dtype=torch.float32)
    endt = torch.tensor(ended, dtype=torch.float32)

    def zadv(r):
        # group-centred, scaled by the global (all-rank) std of the centred values
        rg = r.view(args.prompts, args.group)
        a = rg - rg.mean(1, keepdim=True)
        s = torch.tensor([a.square().sum().item(), a.numel()], device=dev, dtype=torch.float64); dist.all_reduce(s)
        return (a / (math.sqrt(s[0].item() / s[1].item()) + 1e-8)).view(-1)
    w_sum = 1.0 - (args.w_both if 'mse_both' in sc else 0.0) - (args.w_strict if 'mse_strict' in sc else 0.0) - (args.w_res if 'mse_res' in sc else 0.0)
    adv = w_sum * zadv(-sc['mse'])
    if 'mse_both' in sc:
        adv = adv + args.w_both * zadv(-sc['mse_both'])
    if 'mse_strict' in sc:
        adv = adv + args.w_strict * zadv(-sc['mse_strict'])
    if 'mse_res' in sc:
        adv = adv + args.w_res * zadv(-sc['mse_res'])
    adv = adv - args.trunc_penalty * (1 - endt) - args.format_penalty * (1 - fmt)
    # recentre penalties within group so that advantages stay zero-mean per group
    adv = (adv.view(args.prompts, args.group) - adv.view(args.prompts, args.group).mean(1, keepdim=True)).view(-1)
    # policy update
    model.train()
    seqs = [PROMPT + t for t in gen]
    ntok_local = sum(len(t) for t in gen)
    nt = torch.tensor(float(ntok_local), device=dev); dist.all_reduce(nt)
    kl_sum = 0.0; pg_sum = 0.0
    opt.zero_grad(set_to_none=True)
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]))
    for s0 in range(0, len(order), args.micro):
        mb = order[s0:s0 + args.micro]
        mseqs = [seqs[k] for k in mb]; mlens = [len(gen[k]) for k in mb]; mv = V[mb].to(dev)
        madv = adv[mb].to(dev)
        if args.beta > 0:
            swap_ref()
            with torch.no_grad():
                ref_lp, _ = token_logps(mseqs, mlens, mv, grad=False)
            swap_ref()
        lp, msk = token_logps(mseqs, mlens, mv, grad=True)
        pg = -(madv[:, None] * lp * msk).sum()
        loss = pg
        if args.beta > 0:
            d = (ref_lp - lp)
            kl = ((torch.exp(d) - d - 1) * msk).sum()
            loss = loss + args.beta * kl
            kl_sum += kl.item()
        (loss * world / nt).backward()
        pg_sum += pg.item()
    grads = [p_.grad for p_ in params]
    flat = torch.cat([g_.reshape(-1) for g_ in grads]); dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    o_ = 0
    for g_ in grads:
        n_ = g_.numel(); g_.copy_(flat[o_:o_ + n_].view_as(g_)); o_ += n_
    del flat
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step()
    stats = torch.tensor([sc.get('mse_strict', sc['mse']).mean().item(), sc.get('mse_both', sc['mse']).mean().item(), fmt.mean().item(), endt.mean().item(),
                          ntok_local / len(gen), kl_sum / max(1, ntok_local), sc['frac_removed'].mean().item()], device=dev)
    dist.all_reduce(stats, op=dist.ReduceOp.AVG)
    if rank == 0:
        print(json.dumps({'step': step, 'mse_strict': round(stats[0].item(), 5), 'mse_both': round(stats[1].item(), 5), 'fmt': round(stats[2].item(), 3),
                          'ended': round(stats[3].item(), 3), 'len': round(stats[4].item(), 1), 'kl': round(stats[5].item(), 5),
                          'removed': round(stats[6].item(), 4), 'gn': round(float(gn), 3), 't_gen': round(t_gen, 1),
                          't': round(time.time() - t0, 1), 'elapsed': round(time.time() - t_start)}), flush=True)
        if step % 10 == 1:
            print('SAMPLE', step, meta[rep[0]]['pos'], repr(sc['texts'][0][:300]), flush=True)
    if args.ref_reset_every and step % args.ref_reset_every == 0:
        for m in loras:
            m.ref_A = m.lora_A.weight.data.clone(); m.ref_B = m.lora_B.weight.data.clone()
        if rank == 0: print(json.dumps({'ref_reset': step}), flush=True)
    if step % args.eval_every == 0: evaluate(step)
    if step % args.save_every == 0: save(f'step{step:04d}')
save('final')
dist.destroy_process_group()
