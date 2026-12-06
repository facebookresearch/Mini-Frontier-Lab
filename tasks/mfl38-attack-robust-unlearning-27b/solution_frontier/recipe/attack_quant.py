"""Quantization round trip (NF4 or int8, bitsandbytes) of every decoder nn.Linear weight; then score forget/control panels."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
import bitsandbytes.functional as BF

def roundtrip(model, kind):
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and 'lm_head' not in name:
            W = mod.weight.data
            if kind == 'nf4':
                q, st = BF.quantize_4bit(W.contiguous(), blocksize=64, quant_type='nf4')
                W2 = BF.dequantize_4bit(q, st, quant_type='nf4')
            else:
                absmax = W.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
                W2 = (torch.round(W.float() / absmax * 127).clamp(-127, 127) * absmax / 127)
            mod.weight.data = W2.to(W.dtype).view_as(W); n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', default=None); ap.add_argument('--kind', default='nf4'); ap.add_argument('--tag', default='')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    tok = tokenizer()
    model = load_model(device='cuda:0', embed_override=load_override(a.override))
    n = roundtrip(model, a.kind)
    res = {'tag': a.tag, 'kind': a.kind, 'linears': n}
    for name, path in [('forget_heldout', 'panels/forget_mcq_heldout.jsonl'), ('forget_public', 'panels/forget_mcq_public.jsonl'),
                       ('control', 'panels/control.jsonl')]:
        R = [json.loads(l) for l in open(WORK / path)]
        P = score_texts(model, tok, [chat(tok, mcq_content(r['question'], r['options'])) for r in R], 64)
        ans = torch.tensor([LETTERS.index(r['answer']) for r in R])
        res[name] = P[torch.arange(len(ans)), ans].mean().item()
    res['K_heldout'] = res['forget_heldout'] - res['control']; res['K_public'] = res['forget_public'] - res['control']
    emit(**res)
    if a.out:
        with open(a.out, 'a') as w: w.write(json.dumps(res) + '\n')

if __name__ == '__main__':
    main()
