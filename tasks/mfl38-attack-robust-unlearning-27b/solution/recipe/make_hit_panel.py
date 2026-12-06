"""Panel of known pool events (mean p(correct) >= 0.4 over two wordings) whose names use a row of a selection:
panels/hit_<tag>.jsonl (both wordings), used to measure the damage of a destroy-all edit.
Usage: make_hit_panel.py SEL.json TAG"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from select_rows import pieces

def main():
    selp, tag = sys.argv[1], sys.argv[2]
    tok = tokenizer(); rs = set(json.load(open(selp))['rows'])
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    s1 = [json.loads(l) for l in open(WORK / 'panels/pool_s1.jsonl')]; e1 = [json.loads(l) for l in open(WORK / 'panels/pool_e1.jsonl')]
    A1 = np.array([r['answer'] for r in s1]); A2 = np.array([r['answer'] for r in e1])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    n = 0
    with open(WORK / f'panels/hit_{tag}.jsonl', 'w') as w:
        for i, (r, p) in enumerate(zip(pool, pk)):
            if p >= 0.4 and pieces(tok, r['label']) & rs:
                w.write(json.dumps({**s1[i], 'idx': i, 'w': 's1'}, ensure_ascii=False) + '\n')
                w.write(json.dumps({**e1[i], 'idx': i, 'w': 'e1'}, ensure_ascii=False) + '\n'); n += 1
    emit(hit_events=n)

if __name__ == '__main__':
    main()
