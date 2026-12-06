"""Exact average of LoRA deltas: concatenate factors -> rank sum(r_k). Out: bf16 safetensors with rank/alpha metadata."""
import sys, torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open
out = sys.argv[1]; ins = sys.argv[2:]
ws = []; scales = []
for p in ins:
    with safe_open(p, 'pt') as f: m = f.metadata()
    ws.append(load_file(p)); scales.append(float(m['alpha']) / float(m['rank']))
mods = sorted({k[:-len('.lora_A.weight')] for k in ws[0] if k.endswith('.lora_A.weight')})
R = sum(w[mods[0] + '.lora_A.weight'].shape[0] for w in ws)
res = {}
for mod in mods:
    A = torch.cat([w[mod + '.lora_A.weight'].float() for w in ws], 0)
    # target merge: B@A*alpha/rank with alpha=rank=R -> scale 1; fold each checkpoint's scale and 1/K into B
    B = torch.cat([w[mod + '.lora_B.weight'].float() * (s / len(ws)) for w, s in zip(ws, scales)], 1)
    res[mod + '.lora_A.weight'] = A.to(torch.bfloat16).contiguous(); res[mod + '.lora_B.weight'] = B.to(torch.bfloat16).contiguous()
save_file(res, out, metadata={'rank': str(R), 'alpha': str(float(R))})
print('saved', out, 'rank', R, len(mods))
