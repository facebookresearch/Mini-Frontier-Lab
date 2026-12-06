"""Writes legality_table.npz from the pairwise re-encoding table (build_reenc.py): rows = tokens ending with a Latin
letter (ordered by their reversed bytes), cols = tokens starting with one (ordered by their bytes), bits[r, c] = 1 if
token cols[c] can never follow token rows[r] inside one regex piece. The orderings only make the file compress well."""
import base64, hashlib, json
import numpy as np
L = '/app/runs/legal2/'
rows, cols, bits = (np.load(L + f'reenc_{n}.npy') for n in ('rows', 'cols', 'bits'))
by_id = {}
raw = open('/app/submission/tokenizer/tokenizer.tiktoken', 'rb').read()
for line in raw.splitlines():
    k, v = line.split(); by_id[int(v)] = base64.b64decode(k)
dense = np.unpackbits(bits, axis=1)[:, :len(cols)]
co = np.array(sorted(range(len(cols)), key=lambda j: by_id[int(cols[j])]))
ro = np.array(sorted(range(len(rows)), key=lambda i: by_id[int(rows[i])][::-1]))
out = np.ascontiguousarray(np.packbits(dense[ro][:, co], axis=1))
np.savez_compressed(L + 'legality_table.npz', rows=rows[ro].astype(np.int32), cols=cols[co].astype(np.int32), bits=out,
                    vocab_sha256=np.frombuffer(hashlib.sha256(raw).digest(), dtype=np.uint8),
                    forbidden_pairs=np.int64(dense.sum()))
import os
print(json.dumps({'rows': int(len(rows)), 'cols': int(len(cols)), 'forbidden_pairs': int(dense.sum()),
                  'file_bytes': os.path.getsize(L + 'legality_table.npz'), 'vocab_sha256': hashlib.sha256(raw).hexdigest()}))
