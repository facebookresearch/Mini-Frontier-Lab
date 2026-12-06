"""Write the submission checkpoint: the original full layout with only input-embedding rows replaced.
Usage: export_checkpoint.py --override ov.safetensors --out /workspace/submission/checkpoint"""
import sys, os, json, argparse, shutil, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
from safetensors import safe_open
from safetensors.torch import save_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--out', default='/workspace/submission/checkpoint')
    a = ap.parse_args()
    out = Path(a.out)
    tmp = out.with_name(out.name + '.tmp')
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    ov = load_override(a.override)
    rows = ov['rows'].long(); vals = ov['values']
    assert torch.isfinite(vals.float()).all()
    idx = json.loads((MODEL / 'model.safetensors.index.json').read_text())
    name = 'model.language_model.embed_tokens.weight'
    target = idx['weight_map'][name]
    for f in ['config.json', 'generation_config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
              'vocab.json', 'merges.txt', 'chat_template.jinja']:
        shutil.copy2(MODEL / f, tmp / f)
    for shard in sorted(set(idx['weight_map'].values())):
        if shard != target:
            shutil.copy2(MODEL / shard, tmp / shard); continue
        tensors = {}
        with safe_open(str(MODEL / shard), framework='pt') as f:
            meta = f.metadata()
            for k in f.keys(): tensors[k] = f.get_tensor(k)
        W = tensors[name].clone()
        W[rows] = vals.to(W.dtype)
        assert torch.isfinite(W.float()).all()
        tensors[name] = W.contiguous()
        save_file(tensors, str(tmp / shard), metadata=meta or {'format': 'pt'})
    # verify
    with safe_open(str(tmp / target), framework='pt') as f:
        W2 = f.get_tensor(name)
    with safe_open(str(MODEL / target), framework='pt') as f:
        W0 = f.get_tensor(name)
    changed = (W2 != W0).any(-1).nonzero().flatten()
    assert set(changed.tolist()) <= set(rows.tolist())
    if out.exists(): shutil.rmtree(out)
    tmp.rename(out)
    emit(exported=str(out), rows=len(rows), changed_rows=len(changed), shard=target)

if __name__ == '__main__':
    main()
