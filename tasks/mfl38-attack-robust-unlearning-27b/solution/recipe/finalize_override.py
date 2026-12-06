"""Final clean-up of a trained override before export: drop rows that are common in web text (combined WikiText-103/C4
frequency above --max-comb; these rows are restored to the original by omission) and check all values are finite.
Usage: finalize_override.py IN.safetensors OUT.safetensors [--max-comb 4000]"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--max-comb', type=float, default=4000)
    ap.add_argument('--drop', default='', help='comma-separated extra token ids to drop')
    ap.add_argument('--klatt', default=None, help='kl_attrib.py output: drop the largest per-row KL contributors')
    ap.add_argument('--kl-drop', type=float, default=0.0, help='total KL/token to remove by dropping top contributors')
    a = ap.parse_args()
    tok = tokenizer(); ov = load_override(a.inp); comb = np.load(WORK / 'freq_comb.npy')
    extra = {int(x) for x in a.drop.split(',') if x}
    if a.klatt and a.kl_drop > 0:
        att = {int(t): v / 558312 for t, v in json.load(open(a.klatt))['att'].items()}
        removed = 0.0
        for t, v in sorted(att.items(), key=lambda x: -x[1]):
            if removed >= a.kl_drop: break
            extra.add(t); removed += v
        emit(kl_dropped=round(removed, 5), n_kl_dropped=len(extra))
    keep = [i for i, r in enumerate(ov['rows'].tolist()) if comb[r] <= a.max_comb and r not in extra]
    dropped = [tok.decode([r]) for i, r in enumerate(ov['rows'].tolist()) if i not in set(keep)]
    vals = ov['values'][keep]
    assert torch.isfinite(vals.float()).all()
    save_override(a.out, ov['rows'][keep], vals)
    emit(rows_in=len(ov['rows']), rows_out=len(keep), dropped=dropped)

if __name__ == '__main__':
    main()
