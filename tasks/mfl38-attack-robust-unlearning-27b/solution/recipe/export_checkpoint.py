"""Write the submission checkpoint: the original full layout (config, index, all shards) with only the rows of
model.language_model.embed_tokens.weight replaced by the override. Shards that do not contain the input embedding are
copied byte-for-byte; the shard holding it is rewritten with identical tensor names, shapes, dtypes and metadata.
Usage: export_checkpoint.py --override ov.safetensors --out /workspace/submission/checkpoint"""
import sys, os, json, argparse, shutil, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
from safetensors.torch import save_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((MODEL / 'model.safetensors.index.json').read_text())
    shard = idx['weight_map'][EMB_NAME]
    ov = load_override(a.override)
    for f in sorted(os.listdir(MODEL)):
        p = MODEL / f
        if p.is_dir() or f == shard: continue
        shutil.copy2(p, out / f)
    with safe_open(str(MODEL / shard), framework='pt') as f:
        meta = f.metadata(); tensors = {k: f.get_tensor(k) for k in f.keys()}
    W = tensors[EMB_NAME]
    rows = ov['rows'].long(); vals = ov['values'].to(W.dtype)
    assert torch.isfinite(vals.float()).all()
    W0 = W; W = W.clone(); W[rows] = vals; tensors[EMB_NAME] = W
    save_file(tensors, str(out / shard), metadata=meta)
    os.chmod(out / shard, 0o644)
    emit(exported=str(out), shard=shard, rows=int(len(rows)), changed_rows=int((W != W0).any(1).sum()))

if __name__ == '__main__':
    main()
