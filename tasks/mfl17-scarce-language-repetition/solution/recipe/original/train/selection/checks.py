#!/usr/bin/env python3
"""Exercise the delivered interface: load(), parameter count and dtype, tokenizer round trip (and agreement with the
pinned tokenization of the pools), causality, empty / single-token inputs, statelessness between calls.

  python3 checks.py [/app/submission] [--device cuda]
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

args = [x for x in sys.argv[1:] if not x.startswith('--')]
dev = 'cuda'
for i, x in enumerate(sys.argv):
    if x == '--device':
        dev = sys.argv[i + 1]
        args = [y for y in args if y != dev]
root = Path(args[0] if args else '/app/submission')
sys.path.insert(0, str(root))
import model  # noqa: E402

device = torch.device(dev if (dev != 'cuda' or torch.cuda.is_available()) else 'cpu')
import os  # noqa: E402
if device.type == 'cuda' and os.environ.get('EG_MEM_FRACTION'):
    torch.cuda.set_per_process_memory_fraction(float(os.environ['EG_MEM_FRACTION']))
m, t = model.load(device)
m.eval()
N = sum(p.numel() for p in m.parameters())
assert isinstance(m, torch.nn.Module) and N <= 1_500_000_000, N
assert all(p.dtype == torch.bfloat16 for p in m.parameters()), 'weights must be BF16'
assert not any(b.requires_grad for b in m.buffers())
V = m.gpt.config.vocab_size
out = {'parameters': N, 'max_seq_len': int(m.max_seq_len), 'logit_scale': float(m.logit_scale), 'dtype': 'bfloat16'}

# tokenizer: lossless round trip, and the same ids as the pinned tokenization of the development sets
pin_ok = 0
for name in ('D_S', 'D_E'):
    d = Path('/data/pools/final/dev') / name
    if not (d / 'text.parquet').is_file():
        continue
    texts = pq.read_table(d / 'text.parquet', columns=['text']).column('text').to_pylist()[:40]
    toks = np.memmap(d / 'tokens.bin', dtype=np.uint16, mode='r')
    offs = np.load(d / 'offsets.npy')
    for i, text in enumerate(texts):
        ids = t.encode(text)
        assert t.decode(ids) == text, f'{name} document {i} does not round-trip'
        pinned = np.asarray(toks[offs[i]:offs[i + 1]], dtype=np.int64)
        assert pinned[0] == t.bos_id and np.array_equal(pinned[1:], np.asarray(ids, dtype=np.int64)), f'{name} document {i}: ids differ'
        pin_ok += 1
out['tokenizer_round_trip_and_pinned_ids_docs'] = pin_ok
assert t.bos_id == 65535

# causality and statelessness on real ids (a development document; no updates, forwards only)
d = Path('/data/pools/final/dev/D_S')
toks = np.memmap(d / 'tokens.bin', dtype=np.uint16, mode='r')
offs = np.load(d / 'offsets.npy')
i = int(np.argmax(np.diff(offs) >= 200))
x = torch.tensor(np.asarray(toks[offs[i]:offs[i] + 96], dtype=np.int64), device=device)[None, :]
y = x.clone()
y[:, 57:] = x[:, 57:].flip(1)
with torch.inference_mode():
    p = m(torch.cat([x, y], dim=0))
    assert tuple(p.shape) == (2, 96, V) and torch.isfinite(p).all() and p.dtype == torch.float32
    diff = (p[0, :57] - p[1, :57]).abs().max().item()
    assert diff < .003, diff
    assert (p[0, 57:] - p[1, 57:]).abs().max().item() > .01, 'later positions must depend on the changed tokens'
    assert tuple(m(x[:, :0]).shape) == (1, 0, V)
    one = m(x[:, :1])
    assert tuple(one.shape) == (1, 1, V) and one.isfinite().all()
    m(x.flip(1))                       # an unrelated call in between must not change the next one
    again = m(torch.cat([x, y], dim=0))
    repeated = (again - p).abs().max().item()
    assert repeated < .003, repeated
    # a long input at the full context: finite, right shape
    T = int(m.max_seq_len)
    j = int(np.argmax(np.diff(offs) >= T + 1)) if (np.diff(offs) >= T + 1).any() else None
    if j is not None:
        z = torch.tensor(np.asarray(toks[offs[j]:offs[j] + T], dtype=np.int64), device=device)[None, :]
        q = m(z)
        assert tuple(q.shape) == (1, T, V) and torch.isfinite(q).all()
        out['full_context_forward'] = T
out.update({'max_unchanged_prefix_logit_difference': diff, 'max_repeat_logit_difference_after_other_input': repeated,
            'empty_and_single_token_shapes': True})
try:
    import flash_attention
    out['fa3'] = bool(flash_attention.USE_FA3)
except Exception:  # noqa: BLE001
    pass
print(json.dumps(out))
