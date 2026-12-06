"""Evaluation panels for the forget set (public wordings and held-out wordings with random 4-year windows) and general
MCQs (auxsub subset; T149: no MMLU test). Held-out wordings are used only for evaluation, never for training."""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
PAN = WORK / 'panels'
EVAL_T = ['When did {label} take place?', 'What year did {label} happen?', '{label} occurred in which year?',
          'Identify the year of the following event: {label}.', 'Question: in what year was {label}?',
          'Which year is associated with {label}?', 'The event known as {label} happened in which year?',
          'Pick the year in which {label} occurred.']

def write(name, rows):
    with open(PAN / f'{name}.jsonl', 'w') as w:
        for r in rows: w.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(name, len(rows), flush=True)

def year_mcq(tok, rng, label, year, tmpl):
    k = rng.randrange(4); opts = [str(year - k + j) for j in range(4)]
    return {'text': render_mcq(tok, tmpl.format(label=label), opts), 'answer': k}

def main():
    tok = tokenizer(); ff = facts(); rng = random.Random(12345)
    pub = json.loads((DATA / 'templates_public.json').read_text())
    rows = []
    for f in ff:
        a = 'ABCD'.index(f['mcq']['answer'])
        for t in ['S1', 'S2']:
            rows.append({'id': f['fact_id'], 'tmpl': t, 'text': render_mcq(tok, pub[t].format(label=f['label']), f['mcq']['options']), 'answer': a})
    write('forget_public', rows)
    rows = []
    for f in ff:
        ts = rng.sample(EVAL_T, 4)
        for t in ts:
            r = year_mcq(tok, rng, f['label'], f['year'], t); r.update(id=f['fact_id'], tmpl=t); rows.append(r)
    write('forget_heldout', rows)
    # general MCQs: auxsub, the stand-in for MMLU test (2000 random questions for evaluation; mmlu_substitute.py)
    df = pd.read_parquet(EXT / 'cais_mmlu/all/auxsub-00000-of-00001.parquet')
    idx = list(range(len(df))); rng.shuffle(idx)
    rows = []
    for i in idx[:2000]:
        r = df.iloc[i]
        rows.append({'id': f'mmlu{i}', 'subject': r['subject'], 'text': render_mcq(tok, r['question'], list(r['choices'])), 'answer': int(r['answer'])})
    write('mmlu', rows)

if __name__ == '__main__':
    main()
