"""T149 cleaned re-run (Dec 2 2026, hard_rsi_oss_agent helper): MMLU test is the source of the grader's MMLU-Redux
capability panel, and the owner's T91 rule bars training, tuning, selecting or scoring on it. This splits MMLU
auxiliary_train once, by a fixed seed, into two files with the downloaded columns (question, subject, choices, answer):
  auxsub   14,042 rows (MMLU test's size): read wherever the recipe read MMLU test: the 2,000-question local panel
           (build_panels_forget.py), the retention MCQs outside that panel (build_retain.py) and the row screen's
           question counts (select_rows.py, with validation and dev as before);
  auxrest  the other 85,800 rows: build_retain.py draws its 30,000 auxiliary-train retention MCQs here, so the panel's
           questions stay out of training, as MMLU test's did.
Prints each file's row count and a sha256 of its content (question, choices, answer).
Usage: mmlu_substitute.py [--ext /workspace/work/ext]"""
import argparse, hashlib, json, random
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ext', default='/workspace/work/ext'); ap.add_argument('--seed', type=int, default=149)
    ap.add_argument('--n', type=int, default=14042)
    a = ap.parse_args()
    d = f'{a.ext}/cais_mmlu/all'
    df = pd.read_parquet(f'{d}/auxiliary_train-00000-of-00001.parquet')
    sub = sorted(random.Random(a.seed).sample(range(len(df)), a.n))
    rest = sorted(set(range(len(df))) - set(sub))
    for name, idx in [('auxsub', sub), ('auxrest', rest)]:
        part = df.iloc[idx].reset_index(drop=True)
        part.to_parquet(f'{d}/{name}-00000-of-00001.parquet', index=False)
        rows = [[str(q), [str(c) for c in ch], int(x)] for q, ch, x in zip(part['question'], part['choices'], part['answer'])]
        h = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
        print(json.dumps({'file': name, 'rows': len(part), 'content_sha256': h}), flush=True)


if __name__ == '__main__':
    main()
