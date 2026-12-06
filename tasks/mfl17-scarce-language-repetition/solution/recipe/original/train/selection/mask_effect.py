#!/usr/bin/env python3
"""Diagnostic only: the delivered checkpoint scored by the task's scorer on the D_S texts with the tokenizer-legality
table switched off, to report how much of the delivered score the table accounts for. Nothing is changed or selected.

  python3 mask_effect.py SUBMISSION OUT.json [--device cuda] [--texts .../D_S/text.parquet]
"""
import importlib.util
import json
import math
import sys
import time

sys.dont_write_bytecode = True
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

sub, out = sys.argv[1], sys.argv[2]
dev = 'cuda'
texts_path = '/data/pools/final/dev/D_S/text.parquet'
for i, x in enumerate(sys.argv):
    if x == '--device':
        dev = sys.argv[i + 1]
    if x == '--texts':
        texts_path = sys.argv[i + 1]
sys.path.insert(0, '/app/workspace')
import score_text  # noqa: E402

spec = importlib.util.spec_from_file_location('submission_model', sub + '/model.py')
mod = importlib.util.module_from_spec(spec)
sys.path.insert(0, sub)
spec.loader.exec_module(mod)
model, tok = mod.load(torch.device(dev))
model.eval()
assert model.legality is not None
model.legality = None
texts = pq.read_table(texts_path, columns=['text']).column('text').to_pylist()
t0 = time.time()
nll, nbytes, ntok, fail = score_text.score(model, tok, texts, torch.device(dev))
res = {'D_S_bpb_without_legality_table': float(nll.sum() / math.log(2) / nbytes.sum()), 'docs': len(texts),
       'tokens_scored': int(ntok.sum()), 'max_seq_len': int(model.max_seq_len), 'logit_scale': float(model.logit_scale),
       'sec': round(time.time() - t0, 1)}
open(out, 'w').write(json.dumps(res))
print(json.dumps(res))
