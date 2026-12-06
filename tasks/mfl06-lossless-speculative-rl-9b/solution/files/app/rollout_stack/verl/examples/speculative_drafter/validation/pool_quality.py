"""Compare two complete, independent draws of the same public quality panel."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(root, arm):
    files = sorted(root.glob(f'quality_{arm}_*.json'))
    assert len(files) == 4
    rows = [r for f in files for r in json.loads(f.read_text())]
    by_id = {(r['tag'], r['k']):r for r in rows}
    assert len(by_id) == len(rows) and {k for _,k in by_id} == {0,1}
    return by_id


def summarize(left, right):
    arms = ('off', 'on')
    items = [[read(root, a) for a in arms] for root in (left, right)]
    keys = sorted(items[0][0])
    assert all(keys == sorted(d) for group in items for d in group)
    tags = sorted(set(t for t,_ in keys))
    assert len(keys) == 2*len(tags)
    arrays = np.array([[[[d[(t,k)]['correct'] for k in (0,1)] for t in tags]
                         for d in group] for group in items], dtype=float)
    result = {}
    for name, x in (('first',arrays[:1]), ('repeat',arrays[1:]), ('pooled',arrays)):
        rate = x.mean(axis=(0,2,3))
        delta = (x[:,1,:,:] - x[:,0,:,:]).mean(axis=(0,2))
        rng = np.random.default_rng(55317)
        ci = np.quantile(rng.choice(delta,(20000,len(tags)),replace=True).mean(1),[.025,.975])
        result[name] = dict(prompts=len(tags), completions_per_arm=int(x.shape[0]*len(keys)),
                            off=float(rate[0]), on=float(rate[1]), difference=float(delta.mean()),
                            paired_prompt_95=ci.tolist())
    return result


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    for name in ('first','repeat','output'):
        cli.add_argument(name,type=Path)
    a=cli.parse_args()
    d={key:summarize(a.first/path,a.repeat/path) for key,path in
       [('all','quality'),('no_overlap','no_duplicate_prompts/quality')]}
    a.output.write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(d,indent=1))
