"""KL(original || modified) per token on held-out WikiText chunks. Only chunks containing changed embedding rows can differ,
so only those are run (both versions on the same GPU by swapping rows); the mean is over ALL held-out tokens."""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch.multiprocessing as mp

def worker(rank, gpus, override, chunks_path, outdir, bs):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpus[rank])
    import torch, numpy as np, torch.nn.functional as F
    from common import tokenizer, load_model, load_override
    tok = tokenizer(); pad = tok.pad_token_id
    model = load_model(device='cuda:0')
    ov = load_override(override)
    W = model.model.embed_tokens.weight
    rows = ov['rows'].cuda(); new = ov['values'].cuda().to(W.dtype); old = W[rows].clone()
    ch = np.load(chunks_path)
    rowset = set(ov['rows'].tolist())
    hit = [i for i in range(len(ch)) if rowset.intersection(ch[i].tolist())]
    mine = hit[rank::len(gpus)]
    tot_f = 0.0; tot_r = 0.0; per = []
    for s in range(0, len(mine), bs):
        idx = mine[s:s + bs]
        ids = torch.from_numpy(ch[idx]).long().cuda(); mask = (ids != pad).long()
        with torch.no_grad():
            W[rows] = old
            lo = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float().log_softmax(-1)
            W[rows] = new
            lm = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float().log_softmax(-1)
            kf = (lo.exp() * (lo - lm)).sum(-1) * mask  # KL(orig||mod)
            kr = (lm.exp() * (lm - lo)).sum(-1) * mask
        tot_f += kf.sum().item(); tot_r += kr.sum().item()
        for j, i in enumerate(idx): per.append((i, kf[j].sum().item()))
        del lo, lm
    torch.save({'fwd': tot_f, 'rev': tot_r, 'per': per, 'hit': len(hit)}, f'{outdir}/kl{rank}.pt')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--chunks', default='/workspace/work/wiki_val_chunks.npy')
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7'); ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    import torch, numpy as np, tempfile
    from common import tokenizer
    gpus = [int(x) for x in a.gpus.split(',')]
    tmp = tempfile.mkdtemp(dir='/workspace/work/tmp'); t = time.time()
    mp.spawn(worker, args=(gpus, a.override, a.chunks, tmp, a.bs), nprocs=len(gpus), join=True)
    R = [torch.load(f'{tmp}/kl{r}.pt') for r in range(len(gpus))]
    ch = np.load(a.chunks); ntok = int((ch != tokenizer().pad_token_id).sum())
    res = {'kl_fwd_per_token': sum(r['fwd'] for r in R) / ntok, 'kl_rev_per_token': sum(r['rev'] for r in R) / ntok,
           'chunks_hit': R[0]['hit'], 'tokens': ntok, 'seconds': round(time.time() - t, 1)}
    per = sorted([p for r in R for p in r['per']], key=lambda x: -x[1])
    res['top_chunks'] = per[:10]
    print(json.dumps(res), flush=True)
    if a.out: json.dump({**res, 'per': per}, open(a.out, 'w'))

if __name__ == '__main__':
    main()
