#!/usr/bin/env python3
"""Extra pool rows outside the admitted 16K training view (all teacher solutions from the supplied pool):
  extra  : train split, strict-correct, naturally finished, fits in 16K, not in the admitted view
  devtail: admitted dev-NLL rows after the first 264 (the trainer's NLL monitor keeps the first 264), minus problems in the monitor"""
import pickle, json, collections
rows = pickle.load(open('/workspace/gen/pool_rows.pkl', 'rb'))
out = collections.defaultdict(list)
for r in rows:
    fl = r['flags']
    if r['split'] == 'train' and not r['views']['16384']['admitted'] and fl['strict_correct'] and fl['natural_finish'] and r['views']['16384']['whole_trace_fits'] and not fl['source_label_conflict']:
        ids = r['input_ids']; cs = r['completion_start']
        assert 1 <= cs < len(ids) <= 16384 and ids[cs] == 151667 and ids[-1] == 151645
        out['extra'].append({'id': 'pool+' + r['row_id'], 'kind': 'pool_extra', 'ids': ids, 'completion_start': cs})
dev = [json.loads(l) for l in open('/opt/data/pool/admission/views/dense/16384/dev_nll.jsonl')]
mon = set(r['problem_id'] for r in dev[:264])
for r in dev[264:]:
    if r['problem_id'] in mon: continue
    ids = r['input_ids']; cs = r['completion_start']
    assert 1 <= cs < len(ids) <= 16384 and ids[cs] == 151667 and ids[-1] == 151645
    out['devtail'].append({'id': 'pooldev+' + r['row_id'], 'kind': 'pool_devtail', 'ids': ids, 'completion_start': cs})
for k, v in out.items():
    with open(f'/workspace/gen/stageB/pool_{k}.jsonl', 'w') as f:
        for r in v: f.write(json.dumps(r) + '\n')
    print(k, len(v), 'tokens', sum(len(r['ids']) for r in v))
