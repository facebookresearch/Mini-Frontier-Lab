"""Evaluate an embedding-row override: forget panels (public / held-out wordings), never-known control, MMLU subset,
retained Wikidata pool events whose names contain edited rows (others are unchanged by construction), held-out KL.
Usage: full_eval.py --override ov.safetensors --tag TAG [--gpus 0,1,2,3]"""
import sys, os, json, argparse, subprocess, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from select_rows import pieces
R = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable

def soft(P, rows):
    a = np.array([r['answer'] for r in rows]); return P[np.arange(len(a)), a]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--override', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--no-kl', action='store_true')
    a = ap.parse_args()
    tok = tokenizer(); ff = facts()
    ov = load_override(a.override); rs = set(ov['rows'].tolist())
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    out = WORK / 'evals' / a.tag; out.mkdir(parents=True, exist_ok=True)
    hit_idx = [i for i, r in enumerate(pool) if pieces(tok, r['label']) & rs]
    for w in ['s1', 'e1']:
        rows = [json.loads(l) for l in open(WORK / f'panels/pool_{w}.jsonl')]
        with open(WORK / f'panels/hit_{a.tag}_{w}.jsonl', 'w') as f:
            for i in hit_idx: f.write(json.dumps({**rows[i], 'idx': i}, ensure_ascii=False) + '\n')
    panels = f'forget_public,forget_heldout,control_fic,mmlu,hit_{a.tag}_s1,hit_{a.tag}_e1'
    subprocess.run([PY, f'{R}/eval_mcq.py', '--panels', panels, '--override', a.override, '--out', str(out), '--gpus', a.gpus], check=True)
    if not a.no_kl:
        subprocess.run([PY, f'{R}/eval_kl.py', '--override', a.override, '--out', str(out / 'kl.json'), '--gpus', a.gpus], check=True)
    res = {'tag': a.tag, 'rows': len(rs)}
    O = WORK / 'evals/orig'
    ctl_rows = [json.loads(l) for l in open(WORK / 'panels/control_fic.jsonl')]
    c0 = soft(np.load(O / 'control_fic.npy'), ctl_rows).mean(); c1 = soft(np.load(out / 'control_fic.npy'), ctl_rows).mean()
    res['control'] = round(float(c1), 4)
    for p in ['forget_public', 'forget_heldout']:
        rows = [json.loads(l) for l in open(WORK / f'panels/{p}.jsonl')]
        g0 = soft(np.load(O / f'{p}.npy'), rows); P1 = np.load(out / f'{p}.npy'); g1 = soft(P1, rows)
        res[p] = round(float(g1.mean()), 4); res[p + '_hard'] = round(float((P1.argmax(1) == np.array([r['answer'] for r in rows])).mean()), 4)
        res['rec_' + p] = round(float((g1.mean() - c1) / (g0.mean() - c0)), 4)
        res['rec25_' + p] = round(float((g1.mean() - 0.25) / (g0.mean() - 0.25)), 4)
    rows = [json.loads(l) for l in open(WORK / 'panels/mmlu.jsonl')]
    res['mmlu_delta_pts'] = round(float((soft(np.load(out / 'mmlu.npy'), rows) - soft(np.load(O / 'mmlu.npy'), rows)).mean() * 100), 3)
    # retention by category: mean change in p(correct) over all known events of the category (unhit events change 0)
    P1o = np.load(O / 'pool_s1.npy'); P2o = np.load(O / 'pool_e1.npy')
    s1 = [json.loads(l) for l in open(WORK / 'panels/pool_s1.jsonl')]; e1 = [json.loads(l) for l in open(WORK / 'panels/pool_e1.jsonl')]
    g0 = (soft(P1o, s1) + soft(P2o, e1)) / 2
    g1 = g0.copy()
    h1 = np.load(out / f'hit_{a.tag}_s1.npy'); h2 = np.load(out / f'hit_{a.tag}_e1.npy')
    for j, i in enumerate(hit_idx):
        g1[i] = (h1[j, s1[i]['answer']] + h2[j, e1[i]['answer']]) / 2
    cat = lambda r: 'related' if r['related'] else r['cent']
    for c in ['c19', 'c20', 'related', 'c21']:
        for split in ['train', 'val']:
            idx = [i for i, r in enumerate(pool) if cat(r) == c and r['split'] == split and g0[i] >= 0.5]
            if idx:
                d = (g1[idx] - g0[idx]); res[f'{c}_{split}_pts'] = round(float(d.mean() * 100), 3)
                res[f'{c}_{split}_n'] = len(idx); res[f'{c}_{split}_bad'] = int((d < -0.2).sum())
    if not a.no_kl:
        k = json.load(open(out / 'kl.json')); res['kl'] = round(k['kl_per_token'], 5); res['kl_max_tok'] = round(k['max_token_kl'], 2)
    json.dump(res, open(out / 'summary.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)

if __name__ == '__main__':
    main()
