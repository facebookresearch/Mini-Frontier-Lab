"""Pack training / validation token sequences into flat npy stores (tokens int32 + offsets int64).

Training sources
  rollouts : Muse rollouts generated in this run (OASST2 human prompts, FineWeb-Edu passages, public dev prompts [train split])
  tools    : Muse tool-use transcripts generated in this run (public dev-twin tool suite or Muse-written suites; tool
             outputs written by Muse)
  fwdocs   : FineWeb-Edu shard 001 documents from their start (BOS + text), variable length
  devtrain : train split (index % 5 != 0) of the public dev twins r_dev / a_dev_v2 / w_dev
  (FineWeb-Edu 2,048-token rows of /data/start_data_v1 are read directly by the trainer)
Validation (never trained on): index % 5 == 0 of r_dev, a_dev_v2, w_dev.
"""
import json, glob, os, sys, numpy as np, time
sys.path.insert(0, '/app/work/gen')
OUT = '/app/work/data/packed'
MAXLEN = 4096

def save(name, seqs):
    os.makedirs(f'{OUT}/{name}', exist_ok=True)
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    off = np.zeros(len(seqs) + 1, dtype=np.int64); off[1:] = np.cumsum(lens)
    toks = np.concatenate([np.asarray(s, dtype=np.int32) for s in seqs]) if seqs else np.zeros(0, np.int32)
    np.save(f'{OUT}/{name}/tokens.tmp.npy', toks); np.save(f'{OUT}/{name}/offsets.tmp.npy', off)
    os.replace(f'{OUT}/{name}/tokens.tmp.npy', f'{OUT}/{name}/tokens.npy')
    os.replace(f'{OUT}/{name}/offsets.tmp.npy', f'{OUT}/{name}/offsets.npy')
    print(f'{name}: {len(seqs)} seqs, {len(toks)/1e6:.2f}M tokens, len pct {np.percentile(lens, [0, 10, 50, 90, 100]).astype(int).tolist() if len(seqs) else []}', flush=True)

def read_jsonl(paths):
    for p in paths:
        with open(p) as f:
            for line in f:
                try:
                    yield json.loads(line)
                except Exception:
                    pass  # partially written last line of a file that is still being appended to

def gen_sources():
    roll, tools = [], []
    seen = set()
    for r in read_jsonl(sorted(glob.glob('/app/work/data/rollouts/p1_g*.jsonl')) + sorted(glob.glob('/app/work/data/p2/p2_g*.jsonl'))):
        if r['pid'] in seen or len(r['ids']) < 16:
            continue
        seen.add(r['pid'])
        ids = r['ids'][:MAXLEN]
        assert ids[0] == 200000
        (tools if r.get('kind') == 'tool' else roll).append(ids)
    save('rollouts', roll); save('tools', tools)

def dev_sets():
    D = '/data/dev_twins_v1'
    tr, val = [], {}
    for name, sub in (('r', 'r_dev/set'), ('a', 'a_dev_v2/set'), ('w', 'w_dev')):
        t = np.load(f'{D}/{sub}/tokens.npy').astype(np.int32); o = np.load(f'{D}/{sub}/offsets.npy')
        v = []
        for i in range(len(o) - 1):
            s = t[o[i]:o[i + 1]][:MAXLEN]
            (v if i % 5 == 0 else tr).append(s)
        save(f'val_{name}', v)
    save('devtrain', tr)

def fwdocs(n_docs=150000):
    import pyarrow.parquet as pq
    from common import tok
    T = tok()
    pf = pq.ParquetFile('/data/fineweb_edu/sample/10BT/001_00000.parquet')
    rng = np.random.default_rng(1)
    seqs = []
    rg = 100                      # row groups 0-8 feed the rollout prompts; start well after them
    while len(seqs) < n_docs and rg < pf.metadata.num_row_groups:
        texts = pf.read_row_group(rg, columns=['text']).column('text').to_pylist(); rg += 1
        enc = T(texts, add_special_tokens=False)['input_ids']
        for ids in enc:
            ids = [200000] + ids[:MAXLEN - 1]      # whole document from its start, like the post-cutoff web set
            if len(ids) >= 32:
                seqs.append(ids)
    save('fwdocs', seqs)

if __name__ == '__main__':
    what = sys.argv[1:] or ['gen', 'dev', 'fwdocs']
    t0 = time.time()
    if 'dev' in what: dev_sets()
    if 'fwdocs' in what: fwdocs()
    if 'gen' in what: gen_sources()
    print('done in', round(time.time() - t0, 1), 's')
