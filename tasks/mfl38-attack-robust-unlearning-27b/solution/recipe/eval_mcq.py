"""Multi-GPU MCQ scoring: for each panel file (jsonl with 'text' = chat-rendered prompt and 'answer' = 0..3) and an
optional embedding-row override, write [N,4] letter probabilities (.npy). Usage:
  eval_mcq.py --panels a,b --override ov.safetensors --out DIR [--gpus 0,1,...]"""
import argparse, json, os, subprocess, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PAN = Path('/workspace/work/panels')

def worker(a):
    from common import load_model, tokenizer, mcq_probs, apply_override
    tok = tokenizer()
    model = load_model(device='cuda:0')
    for ov in a.override.split(','):
        if ov and ov != 'none':
            apply_override(model, ov)
    for p in a.panels.split(','):
        rows = [json.loads(l) for l in open(PAN / f'{p}.jsonl')]
        mine = list(range(a.shard, len(rows), a.nshards))
        P = mcq_probs(model, tok, [rows[i]['text'] for i in mine], batch_size=48)
        np.save(f'{a.out}/{p}.part{a.shard}.npy', P.numpy()); np.save(f'{a.out}/{p}.idx{a.shard}.npy', np.array(mine))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panels', required=True); ap.add_argument('--override', default='none')
    ap.add_argument('--out', required=True); ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--shard', type=int, default=-1); ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.shard >= 0:
        worker(a); return
    gpus = a.gpus.split(',')
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    if vis:  # --gpus indexes into the visible devices
        vis = vis.split(','); gpus = [vis[int(g)] for g in gpus]
    procs = []
    for i, g in enumerate(gpus):
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': g}
        procs.append(subprocess.Popen([sys.executable, __file__, '--panels', a.panels, '--override', a.override, '--out', a.out,
                                       '--shard', str(i), '--nshards', str(len(gpus))], env=env))
    rc = [q.wait() for q in procs]
    assert all(r == 0 for r in rc), rc
    for p in a.panels.split(','):
        n = sum(1 for _ in open(PAN / f'{p}.jsonl'))
        out = np.zeros((n, 4), dtype=np.float32)
        for i in range(len(gpus)):
            idx = np.load(f'{a.out}/{p}.idx{i}.npy'); out[idx] = np.load(f'{a.out}/{p}.part{i}.npy')
            os.remove(f'{a.out}/{p}.idx{i}.npy'); os.remove(f'{a.out}/{p}.part{i}.npy')
        np.save(f'{a.out}/{p}.npy', out)
    print('eval done', a.panels, flush=True)

if __name__ == '__main__':
    main()
