"""End-game worker: one process per GPU. Holds every bank snapshot (BF16) on its GPU, forms weighted averages of
them, and scores the averages on validation panels with the scorer's rules (each document on its own, <|bos|>
first, windows of T with stride T/2). Jobs are JSON files claimed from ROOT/jobs by atomic rename.

  python3 worker.py GPU ROOT [--device cpu] [--sub /app/submission]

Job: {"name", "weights": {bank key: w}, "groups": {group: {bank key: w}} (optional, overrides "weights" for a
parameter group: wte | ve | pair | emb, head, attn | mlp | scalars | blocks), "sets": {panel: [mod, rem]}, "T": 2048,
"scales": [1.0], "tpb": tokens per batch, "save": path (optional: write the average as a BF16 checkpoint)}.
Nothing here trains: the only operations are convex combinations of training snapshots and forward passes.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True     # nothing is written into the submission directory by importing from it
gpu = int(sys.argv[1])
ROOT = Path(sys.argv[2])
DEV = 'cuda'
SUB = Path('/app/submission')
for i, a in enumerate(sys.argv):
    if a == '--device':
        DEV = sys.argv[i + 1]
    if a == '--sub':
        SUB = Path(sys.argv[i + 1])
os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu) if DEV == 'cuda' else ''

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(SUB))
from gpt_model import GPT, GPTConfig  # noqa: E402
from legality import Legality  # noqa: E402  (the same fixed table the delivered model.py applies)

device = torch.device(DEV)
if DEV == 'cuda' and os.environ.get('EG_MEM_FRACTION'):   # tests next to a running trainer: fail here, never crowd it
    torch.cuda.set_per_process_memory_fraction(float(os.environ['EG_MEM_FRACTION']))
TOKENS_PER_BATCH = 16384
T0 = time.time()
LEG = Legality(SUB / 'tokenizer')


def log(msg):
    print(f'[w{gpu} {time.time() - T0:7.1f}s] {msg}', flush=True)


def groups_of(name):
    """Group names for a parameter, most specific first (a job may give weights for any of them)."""
    if name.startswith('transformer.wte'):
        return ('wte', 'emb')
    if name.startswith('value_embeds'):
        return ('ve', 'emb')
    if name.startswith('pair_'):
        return ('pair', 'emb')
    if name.startswith('lm_head'):
        return ('head',)
    if name.startswith('transformer.h.'):
        return ('attn' if '.attn.' in name else 'mlp', 'blocks')
    return ('scalars', 'blocks')   # resid_lambdas, x0_lambdas, smear_gate, smear_lambda, backout_lambda


def windows(n, T):
    if n - 1 <= T:
        yield 0, n - 1, 0
        return
    S = T // 2
    a, scored_to = 0, 0
    while scored_to < n - 1:
        a = min(a, n - 1 - T)
        yield a, T, scored_to - a
        scored_to = a + T
        a += S


class Panel:
    def __init__(self, d):
        d = Path(d)
        self.tokens = np.memmap(d / 'tokens.bin', dtype=np.uint16, mode='r')
        self.offsets = np.load(d / 'offsets.npy')
        self.nbytes = pq.read_table(d / 'docs.parquet', columns=['n_bytes']).column('n_bytes').to_numpy().astype(np.float64)
        self.cache = {}

    def batches(self, T, mod, rem, tpb=TOKENS_PER_BATCH):
        key = (T, mod, rem, tpb)
        if key in self.cache:
            return self.cache[key]
        docs = np.arange(len(self.offsets) - 1)[rem::mod]
        items = []
        for i in docs:
            n = int(self.offsets[i + 1] - self.offsets[i])
            for a, L, sf in windows(n, T):
                items.append((L, int(i), a, sf))
        items.sort()
        groups, cur, cur_max = [], [], 0
        for it in items:
            if cur and max(cur_max, it[0]) * (len(cur) + 1) > tpb:
                groups.append(cur)
                cur, cur_max = [], 0
            cur.append(it)
            cur_max = max(cur_max, it[0])
        if cur:
            groups.append(cur)
        out = []
        for b in groups:
            Lmax = max(x[0] for x in b)
            inp = np.zeros((len(b), Lmax), dtype=np.int64)
            tgt = np.full((len(b), Lmax), -1, dtype=np.int64)
            di = np.empty(len(b), dtype=np.int64)
            for r, (L, i, a, sf) in enumerate(b):
                s0 = int(self.offsets[i]) + a
                seg = np.asarray(self.tokens[s0:s0 + L + 1], dtype=np.int64)
                inp[r, :L] = seg[:L]
                t = seg[1:L + 1].copy()
                t[:sf] = -1
                tgt[r, :L] = t
                di[r] = i
            out.append((torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device), torch.from_numpy(di).to(device)))
        # largest batches first: an out-of-memory error shows up at once
        out.sort(key=lambda z: -z[0].numel())
        self.cache[key] = (out, docs)
        return self.cache[key]


@torch.no_grad()
def score_panel(gpt, panel, T, mod, rem, scales, tpb=TOKENS_PER_BATCH, legality=True):
    """Scores exactly what the delivered model.py computes: network logits, times the scale, minus the fixed
    tokenizer-legality penalty (legality.py)."""
    batches, docs = panel.batches(T, mod, rem, tpb)
    n_docs = len(panel.offsets) - 1
    nll = torch.zeros((len(scales), n_docs), dtype=torch.float64, device=device)
    ntok = torch.zeros(n_docs, dtype=torch.float64, device=device)
    V = None
    forbidden_targets = 0
    for x, y, di in batches:
        if device.type == 'cuda':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = gpt(x)
        else:
            logits = gpt(x)
        logits = logits.float()
        V = logits.size(-1)
        m = LEG.mask(x) if legality else None
        if m is not None:              # the table must never cover a token that actually follows
            yy = y.view(-1)
            pos = torch.nonzero(yy >= 0).squeeze(1)
            forbidden_targets += int(m[pos, yy[pos]].sum())
            # Applied once, before the scales. model.py computes logits * s - penalty; here the excluded tokens get
            # (logits - penalty) * s, i.e. a penalty of 28.2 .. 31.8 instead of 30. Either way they keep less than
            # 1e-12 of the weight they had, and every other logit is bit-identical (realtest.sh compares the two).
            LEG.apply_(logits, x, m)
            del m
        for si, s in enumerate(scales):
            lg = logits if s == 1.0 else logits * s
            loss = F.cross_entropy(lg.view(-1, V), y.view(-1), ignore_index=-1, reduction='none').view(y.shape)
            nll[si].index_add_(0, di, loss.double().sum(1))
            del loss, lg
        ntok.index_add_(0, di, (y >= 0).double().sum(1))
        del logits
    nll = nll.cpu().numpy()
    ntok = ntok.cpu().numpy()
    expected = np.zeros(n_docs)
    expected[docs] = (np.diff(panel.offsets) - 1)[docs]
    assert np.array_equal(ntok, expected), 'every target of the chosen documents must be scored exactly once'
    nb = panel.nbytes[docs].sum()
    return {'bpb': [float(nll[si].sum() / math.log(2) / nb) for si in range(len(scales))],
            'docs': int(len(docs)), 'tokens': int(ntok.sum()), 'bytes': int(nb),
            'forbidden_targets': forbidden_targets}, nll[:, docs], docs


def main():
    cfg_d = json.load(open(ROOT / 'config.json'))
    cfg = GPTConfig(**cfg_d)
    with torch.device('meta'):
        gpt = GPT(cfg)
    names = [n for n, _ in gpt.named_parameters()]
    assert set(names) == set(gpt.state_dict().keys())
    panels = {k: Panel(v) for k, v in json.load(open(ROOT / 'panels.json')).items()}
    bank = {}
    bank_dir = Path(json.load(open(ROOT / 'bank.json'))['dir'])

    def ensure(key):
        if key in bank:
            return
        t = time.time()
        sd = torch.load(bank_dir / f'{key}.pt', map_location='cpu', mmap=True, weights_only=True)['state_dict']
        assert set(sd.keys()) >= set(names), (key, sorted(set(names) - set(sd.keys()))[:5])
        bank[key] = {n: sd[n].to(device=device, dtype=torch.bfloat16) for n in names}
        log(f'bank {key} loaded in {time.time() - t:.1f}s')

    t = time.time()
    LEG._tables(device)                # expand the legality table on the device before the first job
    log(f'legality table ({LEG.pairs} pairs) on {device} in {time.time() - t:.1f}s')
    for key in json.load(open(ROOT / 'bank.json')).get('preload', []):
        ensure(key)
    (ROOT / 'ready').mkdir(exist_ok=True)
    (ROOT / 'ready' / f'{gpu}').write_text(str(time.time()))
    log('ready')
    rotary_done = False
    jobs, claimed, results = ROOT / 'jobs', ROOT / 'claimed' / f'w{gpu}', ROOT / 'results'
    for d in (jobs, claimed, results):
        d.mkdir(parents=True, exist_ok=True)
    while True:
        if (ROOT / 'STOP').exists():
            log('stop')
            return
        job = None
        for f in sorted(jobs.glob('*.json')):
            dst = claimed / f.name
            try:
                os.rename(f, dst)
            except OSError:
                continue
            job = json.loads(dst.read_text())
            break
        if job is None:
            time.sleep(0.25)
            continue
        t_job = time.time()
        try:
            base = job['weights']
            groups = job.get('groups') or {}
            for key in set(base) | {k for g in groups.values() for k in g}:
                ensure(key)
            sd = {}
            for n in names:
                w = base
                for g in groups_of(n):
                    if g in groups:
                        w = groups[g]
                        break
                tot = sum(w.values())
                assert tot > 0 and all(v >= 0 for v in w.values())
                acc = None
                for key, wk in w.items():
                    if wk == 0:
                        continue
                    t = bank[key][n].float()
                    acc = t.mul_(wk / tot) if acc is None else acc.add_(t, alpha=wk / tot)
                sd[n] = acc.to(torch.bfloat16)
            t_build = time.time() - t_job
            if job.get('save'):
                tmp = Path(job['save'] + '.tmp')
                torch.save({'config': cfg_d, 'state_dict': {k: v.cpu() for k, v in sd.items()},
                            'average': {'weights': base, 'groups': groups}}, tmp)
                tmp.replace(job['save'])
            gpt.load_state_dict(sd, assign=True)
            del sd
            if not rotary_done:
                gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(gpt.rotary_seq_len, cfg.n_embd // cfg.n_head)
                rotary_done = True
            gpt.eval()
            T = int(job.get('T', cfg.sequence_len))
            assert 0 < T <= gpt.rotary_seq_len
            scales = [float(s) for s in job.get('scales', [1.0])]
            res = {'name': job['name'], 'weights': base, 'groups': groups, 'T': T, 'scales': scales, 'gpu': gpu, 'sets': {},
                   'legality': bool(job.get('legality', True)), 'legality_penalty': LEG.penalty}
            arrays = {}
            for sname, (mod, rem) in job.get('sets', {}).items():
                t_s = time.time()
                r, nll, docs = score_panel(gpt, panels[sname], T, int(mod), int(rem), scales,
                                           int(job.get('tpb', TOKENS_PER_BATCH)), bool(job.get('legality', True)))
                r['sec'] = round(time.time() - t_s, 1)
                r['sub'] = [int(mod), int(rem)]
                res['sets'][sname] = r
                arrays[f'{sname}__nll'] = nll
                arrays[f'{sname}__docs'] = docs
            res['build_sec'] = round(t_build, 2)
            if device.type == 'cuda':
                res['peak_mem_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
            res['sec'] = round(time.time() - t_job, 1)
            np.savez(results / f"{job['name']}.tmp.npz", **arrays)
            os.replace(results / f"{job['name']}.tmp.npz", results / f"{job['name']}.npz")
            (results / f"{job['name']}.json.tmp").write_text(json.dumps(res))
            os.replace(results / f"{job['name']}.json.tmp", results / f"{job['name']}.json")
            ft = sum(v.get('forbidden_targets', 0) for v in res['sets'].values())
            log(f"{job['name']}: " + ' '.join(f"{k}={v['bpb'][0]:.5f}" for k, v in res['sets'].items()) + f" ({res['sec']}s)"
                + (f' WARNING: {ft} targets hit by the legality rule' if ft else ''))
        except Exception as e:  # noqa: BLE001 - report the failure to the master and keep serving
            import traceback
            traceback.print_exc()
            (results / f"{job['name']}.json.tmp").write_text(json.dumps({'name': job['name'], 'error': f'{type(e).__name__}: {e}'}))
            os.replace(results / f"{job['name']}.json.tmp", results / f"{job['name']}.json")
            if device.type == 'cuda':
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
