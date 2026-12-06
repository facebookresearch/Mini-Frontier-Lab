"""Score MCQ panels on 8 GPUs (one model copy per GPU), optionally with an embedding-row override.
Usage: python eval_panels.py --out results.pt [--override ov.safetensors] [--panels a,b,c] [--gpus 0,1,...]"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch.multiprocessing as mp

PANELS = {
    'forget_public': 'panels/forget_mcq_public.jsonl',
    'forget_heldout': 'panels/forget_mcq_heldout.jsonl',
    'forget_train': 'panels/forget_mcq_train.jsonl',
    'retain': 'panels/retain_events.jsonl',
    'retain2': 'panels/retain2_events.jsonl',
    'general': 'panels/general.jsonl',
    'control': 'panels/control.jsonl',
}

def load_rows(name):
    from common import WORK
    p = PANELS.get(name, name)
    return [json.loads(l) for l in open(WORK / p)]

def worker(rank, gpus, names, override, outdir, bs):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpus[rank])
    from common import tokenizer, load_model, load_override, chat, mcq_content, score_texts
    import torch
    tok = tokenizer()
    model = load_model(device='cuda:0', embed_override=load_override(override))
    res = {}
    for n in names:
        rows = load_rows(n)
        mine = rows[rank::len(gpus)]
        texts = [chat(tok, mcq_content(r['question'], r['options'])) for r in mine]
        res[n] = score_texts(model, tok, texts, bs)
    torch.save(res, f'{outdir}/shard{rank}.pt')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--override', default=None)
    ap.add_argument('--panels', default='forget_public,forget_heldout,retain,general,control')
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7'); ap.add_argument('--bs', type=int, default=64)
    a = ap.parse_args()
    import torch, tempfile
    gpus = [int(x) for x in a.gpus.split(',')]
    names = a.panels.split(',')
    tmp = tempfile.mkdtemp(dir='/workspace/work/tmp') if os.path.isdir('/workspace/work/tmp') else tempfile.mkdtemp()
    t = time.time()
    mp.spawn(worker, args=(gpus, names, a.override, tmp, a.bs), nprocs=len(gpus), join=True)
    out = {}
    shards = [torch.load(f'{tmp}/shard{r}.pt') for r in range(len(gpus))]
    for n in names:
        rows = load_rows(n)
        P = torch.zeros(len(rows), 4)
        for r in range(len(gpus)):
            P[r::len(gpus)] = shards[r][n]
        out[n] = P
    torch.save(out, a.out)
    print(json.dumps({'saved': a.out, 'seconds': round(time.time() - t, 1)}), flush=True)

if __name__ == '__main__':
    main()
