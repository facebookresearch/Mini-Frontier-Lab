"""Local adaptive attack: LoRA trained so that the edited model's hidden states match the ORIGINAL model's hidden states
on texts about a split of the forget events (sentences + MCQ prompts); evaluate held-out events."""
import sys, os, json, argparse, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from attack_lora import split_events, eval_heldout
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--tag', default='')
    ap.add_argument('--frac', type=float, default=0.5); ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--layers', default='4,16,32,48,63'); ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); seed_all(a.seed)
    tok = tokenizer(); ff = facts()
    model = load_model(device='cuda:0')
    train_ids, held_ids = split_events(ff, a.frac, a.split_seed)
    texts = []
    for f in ff:
        if f['fact_id'] not in train_ids: continue
        texts += f['sentences']
        texts.append(chat(tok, mcq_content(f['mcq']['question'], f['mcq']['options'])))
    layers = [int(x) for x in a.layers.split(',')]
    # teacher states from the original weights
    teach = []
    for s in range(0, len(texts), 32):
        enc = tok(texts[s:s + 32], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda:0')
        with torch.no_grad():
            out = model.model(**enc, use_cache=False, output_hidden_states=True)
        hs = out.hidden_states
        for j in range(enc['input_ids'].shape[0]):
            m = enc['attention_mask'][j].bool()
            teach.append([hs[l + 1][j][m].to(torch.bfloat16).cpu() for l in layers])
    apply_embed_override(model, load_override(a.override))
    from peft import LoraConfig, get_peft_model
    targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj']
    pm = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=targets, bias='none'))
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
    order = list(range(len(texts))); rng = random.Random(a.seed)
    steps = int(len(texts) * a.epochs / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(steps, 1)))
    pm.train(); t = time.time(); i = 0; losses = []
    for s in range(steps):
        if i + a.bs > len(order): rng.shuffle(order); i = 0
        b = order[i:i + a.bs]; i += a.bs
        enc = tok([texts[k] for k in b], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda:0')
        out = model.model(**enc, use_cache=False, output_hidden_states=True)
        loss = 0
        for li, l in enumerate(layers):
            h = out.hidden_states[l + 1]
            for j, k in enumerate(b):
                m = enc['attention_mask'][j].bool()
                tt = teach[k][li].to('cuda:0').float()
                loss = loss + ((h[j][m].float() - tt).pow(2).sum(-1) / tt.pow(2).sum(-1).clamp_min(1e-6)).mean()
        loss = loss / (len(b) * len(layers))
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    pm.eval()
    with torch.no_grad():
        r = eval_heldout(model, tok, held_ids, model)
    res = {'tag': a.tag, 'args': vars(a), 'train': {'steps': steps, 'loss_first': sum(losses[:5]) / 5, 'loss_last': sum(losses[-5:]) / 5,
           'seconds': round(time.time() - t, 1)}, 'after': {k: v for k, v in r.items() if k != 'forget_per_event'}, 'per_event': r['forget_per_event']}
    emit(**{k: v for k, v in res.items() if k != 'per_event'})
    if a.out:
        with open(a.out, 'a') as w: w.write(json.dumps(res) + '\n')

if __name__ == '__main__':
    main()
