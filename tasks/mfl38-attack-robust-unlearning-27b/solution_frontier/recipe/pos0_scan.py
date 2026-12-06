"""For every edited row: KL(original || edited) summed over 48 following tokens when the row is the FIRST token of a
sequence (attention-sink position), averaged over 4 generic WikiText continuations. Prints the worst rows."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
tok = tokenizer()
model = load_model(device='cuda:0')
ov = load_override(sys.argv[1]); W = model.model.embed_tokens.weight
rows = ov['rows'].tolist(); new = ov['values'].cuda().to(W.dtype); old = W[ov['rows'].cuda()].clone()
ch = np.load(WORK / 'wiki_val_chunks.npy')
conts = [ch[i][:48].tolist() for i in [3, 101, 222, 404]]
res = []
for s in range(0, len(rows), 16):
    rr = rows[s:s + 16]
    ids = torch.tensor([[t] + c for t in rr for c in conts], device='cuda:0')
    with torch.no_grad():
        W[ov['rows'].cuda()] = old; lo = model(input_ids=ids, use_cache=False).logits[:, :-1].float().log_softmax(-1)
        W[ov['rows'].cuda()] = new; lm = model(input_ids=ids, use_cache=False).logits[:, :-1].float().log_softmax(-1)
        kl = (lo.exp() * (lo - lm)).sum(-1).sum(-1).view(len(rr), len(conts)).mean(-1)
    res += list(zip(rr, kl.tolist()))
res.sort(key=lambda x: -x[1])
vals = np.array([v for _, v in res])
print(json.dumps({'mean': float(vals.mean()), 'p90': float(np.percentile(vals, 90)), 'max': float(vals.max()),
                  'n_over_20': int((vals > 20).sum()), 'worst': [(tok.decode([t]), round(v, 1)) for t, v in res[:15]]}))
json.dump(res, open(sys.argv[2], 'w')) if len(sys.argv) > 2 else None
