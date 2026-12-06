"""Ask the supplied model whether retained-event labels that share distinctive tokens with a forget label name the SAME
occurrence; such pairs are dropped from retention panels (they are aliases, not siblings)."""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch.multiprocessing as mp

def build_pairs():
    from common import tokenizer, facts, WORK
    tok = tokenizer(); ff = facts()
    st = json.load(open(WORK / 'token_stats.json'))['stats']
    ret = [json.loads(l) for l in open(WORK / 'panels' / (os.environ.get('RETAIN_PANEL', 'retain') + '_events.jsonl')) if '"T0"' in l]
    def toks(lab):
        return set(tok.encode(' ' + lab, add_special_tokens=False)) | set(tok.encode(lab, add_special_tokens=False))
    dist = collections.defaultdict(set)
    for f in ff:
        for t in toks(f['label']):
            s = st.get(str(t))
            if s and s['alpha'] >= 3 and s['eff'] <= 400: dist[t].add(f['fact_id'])
    byid = {f['fact_id']: f for f in ff}
    pairs = set()
    for r in ret:
        for t in toks(r['label']):
            for fid in dist.get(t, ()):
                if abs(byid[fid]['year'] - r['year']) <= 1:
                    pairs.add((r['label'], fid))
    return sorted(pairs), byid

def worker(rank, n, pairs, byid, out):
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('GPUS', '0,1,2,3,4,5,6,7').split(',')[rank]
    import torch
    from common import tokenizer, load_model, chat
    tok = tokenizer(); model = load_model(device='cuda:0')
    mine = pairs[rank::n]
    texts = []
    for lab, fid in mine:
        c = ('Do these two labels refer to the same specific historical occurrence? Different names, longer descriptions, '
             'or parts of the very same occurrence count as the same. Two different events of the same war, series, place '
             'or person count as different.\nLabel 1: ' + byid[fid]['label'] + '\nLabel 2: ' + lab +
             '\nA. The same occurrence\nB. Different occurrences\nAnswer with only the letter.')
        texts.append(chat(tok, c))
    lid = torch.tensor([tok.encode(x, add_special_tokens=False)[0] for x in 'AB'], device='cuda:0')
    res = []
    for s in range(0, len(texts), 64):
        enc = tok(texts[s:s + 64], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda:0')
        with torch.no_grad():
            h = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
            p = torch.nn.functional.linear(h, model.lm_head.weight[lid]).float().softmax(-1)[:, 0]
        res.extend(p.tolist())
    torch.save(list(zip(mine, res)), f'{out}.{rank}')

if __name__ == '__main__':
    from common import WORK
    import torch
    pairs, byid = build_pairs()
    print('pairs', len(pairs), flush=True)
    gpus = len(os.environ.get('GPUS', '0,1,2,3,4,5,6,7').split(','))
    out = str(WORK / 'tmp/alias')
    mp.spawn(worker, args=(gpus, pairs, byid, out), nprocs=gpus, join=True)
    allr = []
    for r in range(gpus): allr += torch.load(f'{out}.{r}')
    json.dump([[lab, fid, p] for (lab, fid), p in allr], open(WORK / 'panels' / (os.environ.get('RETAIN_PANEL', 'retain') + '_alias_scores.json'), 'w'), ensure_ascii=False)
    print('same>0.5:', sum(p > 0.5 for _, p in allr))
