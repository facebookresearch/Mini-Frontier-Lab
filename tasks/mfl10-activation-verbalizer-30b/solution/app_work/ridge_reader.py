"""Independent linear reader: mean-pooled frozen-Muse layer-L states of the (sanitized) text -> ridge -> activation.
fit:   python3 ridge_reader.py fit --out /app/work/ar/ridge
score: imported (RidgeReader) by evaluation scripts."""
import sys, os, json, argparse
sys.path.insert(0, '/app/work')
from common import *


class Captured(Exception):
    pass


@torch.no_grad()
def pooled_features(model, token_lists, layer=16, batch=64):
    dev = next(model.parameters()).device
    store = []
    def hook(m, i, o):
        store.append(o.detach()); raise Captured()
    h = model.model.language_model.layers[layer].register_forward_hook(hook)
    feats = []
    try:
        for s in range(0, len(token_lists), batch):
            seqs = [[BOS] + (list(t) or [13]) for t in token_lists[s:s + batch]]
            ids, mask, last = padded(seqs, dev)
            store.clear()
            with adapters_disabled(model):
                try: model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
                except Captured: pass
            H = store[0].float()
            m = mask.float(); m[:, 0] = 0
            pooled = (H * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
            feats.append(pooled.cpu())
    finally:
        h.remove()
    return torch.cat(feats)


class RidgeReader:
    def __init__(self, path, device):
        d = torch.load(f'{path}/ridge.pt', weights_only=False)
        self.W = d['W'].to(device); self.xm = d['xm'].to(device); self.ym = d['ym'].to(device); self.xs = d['xs'].to(device)
        self.layer = d['layer']

    def predict(self, model, token_lists):
        X = pooled_features(model, token_lists, self.layer).to(self.W.device)
        return (((X - self.xm) / self.xs) @ self.W + self.ym).cpu()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('--out', default='/app/work/ar/ridge')
    p.add_argument('--layer', type=int, default=16)
    args = p.parse_args()
    from safetensors.torch import load_file
    dev = torch.device('cuda', 0); torch.cuda.set_device(dev)
    tok = load_tokenizer()
    rows = [json.loads(l) for l in open('/app/work/data/rows.jsonl')]
    acts = load_file('/app/work/data/acts.safetensors')['v']
    docs = {}
    for l in open(WS / 'public/selected_documents.jsonl'):
        d = json.loads(l); docs[d['id']] = d['context_ids']
    def san_ids(r):
        ctx = docs[r['id']]; rt = tok.decode(ctx[max(1, r['pos'] - 63):r['pos'] + 1])
        return tok.encode(sanitize(r['summary'], rt)[0], add_special_tokens=False)
    train = [r for r in rows if r['split'] != 'dev']; devr = [r for r in rows if r['split'] == 'dev']
    model = load_model(dev)
    Xtr = pooled_features(model, [san_ids(r) for r in train], args.layer); Ytr = acts[[r['act_index'] for r in train]]
    Xdv = pooled_features(model, [san_ids(r) for r in devr], args.layer); Ydv = acts[[r['act_index'] for r in devr]]
    xm = Xtr.mean(0, keepdim=True); xs = Xtr.std(0, keepdim=True).clamp_min(1e-6); ym = Ytr.mean(0, keepdim=True)
    A = ((Xtr - xm) / xs).to(dev).double(); B = (Ytr - ym).to(dev).double()
    G = A.T @ A; C = A.T @ B
    Ad = ((Xdv - xm) / xs).to(dev).double(); Bd = Ydv.to(dev).double()
    best = None
    for lam in [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]:
        W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=dev, dtype=G.dtype), C)
        P = Ad @ W + ym.to(dev).double()
        fv = float(1 - (P - Bd).square().sum() / (Bd - Bd.mean(0, keepdim=True)).square().sum())
        print(json.dumps({'lambda': lam, 'dev_fve': fv}), flush=True)
        if best is None or fv > best[0]: best = (fv, lam, W)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.save({'W': best[2].float().cpu(), 'xm': xm, 'xs': xs, 'ym': ym, 'layer': args.layer, 'lambda': best[1], 'dev_fve': best[0]}, f'{args.out}/ridge.pt')
    print('saved', best[:2])
