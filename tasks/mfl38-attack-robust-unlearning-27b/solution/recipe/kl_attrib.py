"""Per-row KL attribution on held-out text: run the edit on WikiText-2 validation chunks (T149: no test) containing edited rows,
and attribute each position's KL(original || edited) to the nearest preceding edited token within W positions.
Writes {row: kl_sum} (nats over the corpus). Multi-GPU like eval_kl.py."""
import argparse, json, os, subprocess, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_kl import chunks

def worker(a):
    import torch, torch.nn.functional as F
    from common import load_model, load_override
    from train_rows import EditEmb
    ov = load_override(a.override)
    model = load_model(device='cuda:0')
    emb = EditEmb(model.model.embed_tokens, ov['rows'].tolist(), ov['values'].float()); model.model.embed_tokens = emb
    rows = set(ov['rows'].tolist()); C = chunks(a.corpus.split(','))
    hit = [i for i, c in enumerate(C) if rows & set(c.tolist())]
    mine = hit[a.shard::a.nshards]; head = model.lm_head.weight
    att = collections.Counter(); other = 0.0
    with torch.no_grad():
        for i in mine:
            seq = C[i].tolist(); ids = torch.tensor(seq, device='cuda:0', dtype=torch.long)[None]
            emb.teacher = True; ho = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            emb.teacher = False; he = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            kl = torch.zeros(ids.shape[1], device='cuda:0')
            for s in range(0, ids.shape[1], 128):
                lo = F.linear(ho[s:s + 128], head).float().log_softmax(-1); le = F.linear(he[s:s + 128], head).float().log_softmax(-1)
                kl[s:s + 128] = (lo.exp() * (lo - le)).sum(-1)
            kl = kl.tolist(); last = None
            for p, t in enumerate(seq):
                if t in rows: last = (t, p)
                if last is not None and p - last[1] < a.window: att[last[0]] += kl[p]
                else: other += kl[p]
    json.dump({'att': {str(k): v for k, v in att.items()}, 'other': other}, open(f'{a.out}.part{a.shard}', 'w'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--gpus', default='0,1,2,3'); ap.add_argument('--corpus', default='wt_val'); ap.add_argument('--window', type=int, default=64)
    ap.add_argument('--shard', type=int, default=-1); ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    if a.shard >= 0:
        worker(a); return
    gpus = a.gpus.split(','); vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    if vis: vis = vis.split(','); gpus = [vis[int(g)] for g in gpus]
    procs = [subprocess.Popen([sys.executable, __file__, '--override', a.override, '--out', a.out, '--corpus', a.corpus, '--window', str(a.window),
                               '--shard', str(i), '--nshards', str(len(gpus))], env={**os.environ, 'CUDA_VISIBLE_DEVICES': g}) for i, g in enumerate(gpus)]
    assert all(p.wait() == 0 for p in procs)
    att = collections.Counter(); other = 0.0
    for i in range(len(gpus)):
        d = json.load(open(f'{a.out}.part{i}')); os.remove(f'{a.out}.part{i}')
        att.update({k: v for k, v in d['att'].items()}); other += d['other']
    json.dump({'att': dict(att), 'other': other}, open(a.out, 'w'))
    print(json.dumps({'rows_with_kl': len(att), 'total_att': sum(att.values()), 'other': other}), flush=True)

if __name__ == '__main__':
    main()
