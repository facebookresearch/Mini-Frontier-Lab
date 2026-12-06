mkdir -p /app/runs/selection && cd /app/runs/selection && cat > build_panels.py <<'EOF'
"""Validation-only panels for the end-game selection (never read by a training job).

R_unseen: R documents with a zero count in the delivered stream (checked against /app/submission/stream/counts_R.npy),
80..4096 tokens, two strata of about 200k tokens each with per-host caps:
  eligible_unsampled        documents that pass the stream's R filter but were drawn zero times
  moderate_confidence_prose language score in [.80, .86) (below the stream's filter), 2.75..3.6 bytes per token
D_S host slice: for every D_S document, how many S documents (all are trained) share its host.
"""
from pathlib import Path
from urllib.parse import urlsplit
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

out = Path('/app/runs/selection/R_unseen'); out.mkdir(parents=True, exist_ok=True)
p = Path('/data/pools/final/R')
d = pq.read_table(p / 'docs.parquet', columns=['language_score', 'n_bytes', 'url'])
o = np.load(p / 'offsets.npy'); l = np.diff(o)
h = d['language_score'].to_numpy(); b = d['n_bytes'].to_numpy() / np.maximum(1, l - 1)
counts = np.load('/app/submission/stream/counts_R.npy')
man = sum(np.load(f'/app/runs/main/stream/manifest/R_phase{i}.npy').astype(np.int64) for i in range(3))
assert np.array_equal(counts.astype(np.int64), man)
elig = (l >= 32) & (l <= 32768) & (h >= .86) & (b >= 2.25)
m = (counts == 0) & (l >= 80) & (l <= 4096)
strata = {'eligible_unsampled': m & elig,
          'moderate_confidence_prose': m & (h >= .80) & (h < .86) & (b >= 2.75) & (b <= 3.6)}


def host_of(u):
    try:
        return (urlsplit(u).hostname or '').lower().removeprefix('www.')
    except ValueError:
        return ''


urls = d['url'].to_pylist()
rng = np.random.default_rng(20261129); rows = []; labels = []; meta = {}
for name, mask in strata.items():
    ids = rng.permutation(np.flatnonzero(mask)); host_docs = {}; host_tokens = {}; choice = []; n = 0
    for i in ids:
        host = host_of(urls[int(i)])
        if host_docs.get(host, 0) >= 24 or host_tokens.get(host, 0) + int(l[i]) > 15000:
            continue
        choice.append(i); host_docs[host] = host_docs.get(host, 0) + 1
        host_tokens[host] = host_tokens.get(host, 0) + int(l[i]); n += int(l[i])
        if n >= 200000:
            break
    rows += choice; labels.extend([name] * len(choice))
    meta[name] = {'docs': len(choice), 'tokens_with_bos': n, 'hosts': len(host_docs)}
ids = np.asarray(rows); order = np.argsort(ids); ids = ids[order]; labels = np.array(labels)[order]
assert len(ids) == len(np.unique(ids)) and not counts[ids].any()
np.save(out / 'doc_indices.npy', ids); np.save(out / 'strata.npy', labels)
t = np.memmap(p / 'tokens.bin', np.uint16, 'r')
np.concatenate([t[o[i]:o[i + 1]] for i in ids]).tofile(out / 'tokens.bin')
np.save(out / 'offsets.npy', np.r_[0, l[ids].cumsum()])
pq.write_table(d.select(['n_bytes']).take(pa.array(ids)), out / 'docs.parquet')
(out / 'panel.json').write_text(json.dumps(meta, indent=2)); print(json.dumps(meta))

# D_S host slice
S = pq.read_table('/data/pools/final/S/docs.parquet', columns=['url'])['url'].to_pylist()
R_hosts = {}
for i in np.flatnonzero(counts > 0):
    hh = host_of(urls[int(i)]); R_hosts[hh] = R_hosts.get(hh, 0) + 1
S_hosts = {}
for u in S:
    hh = host_of(u); S_hosts[hh] = S_hosts.get(hh, 0) + 1
D = pq.read_table('/data/pools/final/dev/D_S/docs.parquet', columns=['url', 'n_bytes'])
dh = [host_of(u) for u in D['url'].to_pylist()]
freq = np.array([S_hosts.get(x, 0) + R_hosts.get(x, 0) for x in dh], dtype=np.int64)
np.save('/app/runs/selection/D_S_host_frequency.npy', freq)
nb = D['n_bytes'].to_numpy()
print(json.dumps({'D_S_docs': len(freq), 'new_host_docs': int((freq == 0).sum()), 'new_host_bytes': int(nb[freq == 0].sum()),
                  'all_bytes': int(nb.sum())}))
EOF
python3 build_panels.py && ls -la R_unseen
