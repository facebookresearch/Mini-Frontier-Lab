"""Model-based token frequency: mean next-token probability of every vocabulary entry over WikiText positions
(a smoothed estimate of how often the model expects each token in general text)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
tok = tokenizer(); pad = tok.pad_token_id
model = load_model(device='cuda:0')
ch = np.load(sys.argv[1]); out = sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
acc = torch.zeros(model.lm_head.weight.shape[0], dtype=torch.float64, device='cuda:0'); n = 0
for s in range(0, len(ch), 8 * step):
    ids = torch.from_numpy(ch[s:s + 8 * step:step]).long().cuda(); m = (ids != pad)
    with torch.no_grad():
        h = model.model(input_ids=ids, attention_mask=m.long(), use_cache=False).last_hidden_state[m]
        for j in range(0, len(h), 1024):
            acc += torch.softmax(model.lm_head(h[j:j + 1024]).float(), -1).sum(0).double()
        n += int(m.sum())
torch.save({'sum': acc.cpu(), 'n': n}, out)
emit(positions=n)
