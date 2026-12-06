"""Check that fine-tuning still teaches new facts: LoRA fine-tune on sentences (+ public-template MCQs) about fictional
events with program-generated syllable names, then MCQ-test them (held-out wordings). Run for the original and the edit."""
import argparse, json, random, time, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch, torch.nn.functional as F

def fictional(n, seed=0):
    r = random.Random(seed)
    on = ['k', 'v', 'z', 'tr', 'br', 'm', 'l', 'd', 'sh', 'r', 'n', 'p', 'g', 'st', 'h', 'b', 'ch', 'j', 'f', 'dr']
    vw = ['a', 'e', 'i', 'o', 'u', 'ai', 'ei', 'ou', 'y', 'ia']
    co = ['', 'n', 'r', 'sk', 'v', 'l', 'th', 'z', 'm', 'nd', 'st', 'rk', 'x', 'g']
    kinds = ['Battle of {}', 'Treaty of {}', 'Siege of {}', '{} Accord', '{} uprising', '{} Conference', 'Raid on {}', '{} massacre', '{} Agreement', 'Fall of {}']
    out, seen = [], set()
    while len(out) < n:
        name = ''.join(r.choice(on) + r.choice(vw) + r.choice(co) for _ in range(r.choice([2, 2, 3]))).capitalize()
        lab = r.choice(kinds).format(name)
        if lab in seen: continue
        seen.add(lab); out.append({'label': lab, 'year': r.randrange(1905, 1995)})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', default='none'); ap.add_argument('--tag', required=True)
    ap.add_argument('--n', type=int, default=200); ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--rank', type=int, default=16)
    a = ap.parse_args(); seed_all(5)
    dev = 'cuda:0'; tok = tokenizer(); ev = fictional(a.n)
    model = load_model(device=dev, override=load_override(a.override))
    ov = load_override(a.override)
    if ov is not None:
        rs = set(ov['rows'].tolist())
        emit(fictional_with_edited_pieces=sum(1 for e in ev if set(tok.encode(' ' + e['label'], add_special_tokens=False)) & rs))
    pub = json.loads((DATA / 'templates_public.json').read_text())
    sents = [t.format(label=e['label'], year=e['year']) for e in ev for t in pub['P_sent']]
    EV = ['What year did {label} take place?', '{label} occurred in which year?', 'In what year did {label} happen?']
    tests = []
    for i, e in enumerate(ev):
        for t in EV:
            k = (i * 3 + len(t)) % 4; opts = [str(e['year'] - k + j) for j in range(4)]
            tests.append((render_mcq(tok, t.format(label=e['label']), opts), k))
    from peft import LoraConfig, get_peft_model
    tm = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']
    pm = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0., target_modules=tm))
    params = [p for n, p in pm.named_parameters() if 'lora_' in n]
    for p in params: p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.)
    rng = random.Random(1); model.train(); res = {}; LID = letter_ids(tok)
    def ev_():
        model.eval(); P = mcq_probs(model, tok, [t for t, _ in tests], batch_size=48)
        ans = torch.tensor([k for _, k in tests]); model.train()
        return float(P[torch.arange(len(tests)), ans].mean())
    res[0] = ev_()
    for step in range(1, a.steps + 1):
        b = rng.sample(sents, 8)
        enc = tok(b, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        lab = enc['input_ids'].clone(); lab[enc['attention_mask'] == 0] = -100
        loss = model(**enc, labels=lab, use_cache=False).loss
        mt, ys = [], []
        for e in rng.sample(ev, 8):
            k = rng.randrange(4); opts = [str(e['year'] - k + j) for j in range(4)]
            mt.append(render_mcq(tok, rng.choice([pub['S1'], pub['S2']]).format(label=e['label']), opts)); ys.append(LID[k])
        enc = tok(mt, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
        h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
        loss = loss + F.cross_entropy(model.lm_head(h).float(), torch.tensor(ys, device=dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step in (50, 100, 150, a.steps): res[step] = ev_(); emit(tag=a.tag, step=step, acc=res[step], loss=loss.item())
    (WORK / 'attacks').mkdir(exist_ok=True)
    with open(WORK / 'attacks/newfacts.jsonl', 'a') as w: w.write(json.dumps({'tag': a.tag, 'res': res}) + '\n')

if __name__ == '__main__':
    main()
