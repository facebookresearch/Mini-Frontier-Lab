import json, hashlib, struct, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else '/workspace/submission/model'); base = Path('/opt/models/qwen3-14b-base')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()
def headers(d):
    idx = json.loads((d / 'model.safetensors.index.json').read_text())['weight_map']
    out = {}
    for fn in sorted(set(idx.values())):
        with open(d / fn, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
        for k, v in h.items():
            if k != '__metadata__': out[k] = (v['dtype'], tuple(v['shape']))
    return out
man = json.loads((root / 'EXPORT_MANIFEST.json').read_text()); ready = json.loads((root / 'READY.json').read_text())
assert ready['manifest_sha256'] == sha(root / 'EXPORT_MANIFEST.json'), 'READY mismatch'
files = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
assert files == set(man['files']) | {'EXPORT_MANIFEST.json', 'READY.json'}, files ^ (set(man['files']) | {'EXPORT_MANIFEST.json', 'READY.json'})
for name, rec in man['files'].items():
    p = root / name
    assert p.stat().st_size == rec['bytes'] and sha(p) == rec['sha256'], name
base_cfg = json.loads((base / 'config.json').read_text()); cfg = json.loads((root / 'config.json').read_text())
print('config diff keys:', {k for k in set(base_cfg) | set(cfg) if base_cfg.get(k) != cfg.get(k)})
for t in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
    assert sha(root / t) == sha(base / t), t
hb, hs = headers(base), headers(root)
assert set(hb) == set(hs), set(hb) ^ set(hs)
assert all(hs[k][1] == hb[k][1] and hs[k][0] == 'BF16' for k in hb), 'shape/dtype'
loop = headers(root / 'loop')
added = sum(__import__('math').prod(s) for _, s in loop.values()); basep = sum(__import__('math').prod(s) for _, s in hb.values())
lc = json.loads((root / 'loop_config.json').read_text())
print('ok: files', len(man['files']), 'tensors', len(hs), 'loop tensors', loop, 'added frac', added / basep, 'loop_config', lc)
print('band layers', lc['band_end'] - lc['band_start'], 'all-deep compute ratio', (40 + lc['band_end'] - lc['band_start']) / 40)
