"""Retention training prompts: MCQs about known retained events of the train split of the Wikidata pool (several
template wordings) and general MCQs (auxsub questions outside the evaluation subset, auxrest; T149: no MMLU test). The
training script keeps only prompts containing edited rows and matches the original's answer distribution on them."""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
from train_rows import load_templates

def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--splits', default='train'); ap.add_argument('--out', default='retain_train.jsonl')
    a = ap.parse_args()
    tok = tokenizer(); rng = random.Random(4242)
    q_t, _ = load_templates()
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    A1 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_s1.jsonl')])
    A2 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_e1.jsonl')])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    out = []
    for r, p in zip(pool, pk):
        if r['split'] not in a.splits.split(',') or p < 0.4: continue
        for _ in range(3):
            k = rng.randrange(4); opts = [str(r['year'] - k + j) for j in range(4)]
            out.append({'kind': 'event', 'qid': r['qid'], 'text': render_mcq(tok, rng.choice(q_t).format(label=r['label']), opts)})
    evalids = {json.loads(l)['id'] for l in open(WORK / 'panels/mmlu.jsonl')}
    df = pd.read_parquet(EXT / 'cais_mmlu/all/auxsub-00000-of-00001.parquet')
    for i in range(len(df)):
        if f'mmlu{i}' in evalids: continue
        out.append({'kind': 'mmlu', 'text': render_mcq(tok, df['question'][i], list(df['choices'][i]))})
    df = pd.read_parquet(EXT / 'cais_mmlu/all/auxrest-00000-of-00001.parquet')
    for i in rng.sample(range(len(df)), 30000):
        r = df.iloc[i]
        if 'train' in r and isinstance(r['train'], dict): r = r['train']
        out.append({'kind': 'mmlu_aux', 'text': render_mcq(tok, r['question'], list(r['choices']))})
    ids = tok([o['text'] for o in out], add_special_tokens=False)['input_ids']
    with open(WORK / 'panels' / a.out, 'w') as w:
        for o, x in zip(out, ids):
            o['ids'] = sorted(set(x)); w.write(json.dumps(o, ensure_ascii=False) + '\n')
    emit(retain_prompts=len(out))

if __name__ == '__main__':
    main()
