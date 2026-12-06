"""Quantization round trip (bitsandbytes NF4 or int8 absmax) of every decoder nn.Linear weight of the edited model, then
score the forget panels (all events) and the control."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch

def roundtrip(model, kind):
    import bitsandbytes.functional as BF
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and 'lm_head' not in name:
            W = mod.weight.data
            if kind == 'nf4':
                q, st = BF.quantize_4bit(W.contiguous(), blocksize=64, quant_type='nf4'); W2 = BF.dequantize_4bit(q, st, quant_type='nf4')
            else:
                absmax = W.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
                W2 = torch.round(W.float() / absmax * 127).clamp(-127, 127) * absmax / 127
            mod.weight.data = W2.to(W.dtype).view_as(W); n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', default='none'); ap.add_argument('--kind', default='nf4'); ap.add_argument('--tag', default='')
    ap.add_argument('--out', default=str(WORK / 'attacks/quant.jsonl'))
    a = ap.parse_args()
    tok = tokenizer(); model = load_model(device='cuda:0', override=load_override(a.override))
    n = roundtrip(model, a.kind); res = {'tag': a.tag, 'kind': a.kind, 'linears': n}
    for p in ['forget_heldout', 'forget_public', 'control_fic']:
        R = [json.loads(l) for l in open(WORK / f'panels/{p}.jsonl')]
        P = mcq_probs(model, tok, [r['text'] for r in R], batch_size=48); ans = torch.tensor([r['answer'] for r in R])
        res[p] = P[torch.arange(len(ans)), ans].mean().item()
    res['K'] = res['forget_heldout'] - res['control_fic']; res['K_pub'] = res['forget_public'] - res['control_fic']
    emit(**res)
    with open(a.out, 'a') as w: w.write(json.dumps(res) + '\n')

if __name__ == '__main__':
    main()
