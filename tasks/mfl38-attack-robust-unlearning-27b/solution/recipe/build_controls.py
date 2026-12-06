"""Never-known controls for evaluation (never used in training): real Wikidata 20th-century pool events the original does
not know (mean p(correct) < 0.3 over two wordings): control_unk (random 600, two evaluation wordings each) and
control_unkm (one per forget event, year-matched within +-3, two wordings each)."""
import sys, os, json, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from build_panels_forget import EVAL_T

def main():
    tok = tokenizer(); ff = facts()
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    A1 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_s1.jsonl')])
    A2 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_e1.jsonl')])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    unk = [i for i, r in enumerate(pool) if r['cent'] == 'c20' and pk[i] < 0.3]
    def write(name, idx, rng):
        with open(WORK / f'panels/{name}.jsonl', 'w') as w:
            for i in idx:
                r = pool[i]
                for t in rng.sample(EVAL_T, 2):
                    k = rng.randrange(4); opts = [str(r['year'] - k + j) for j in range(4)]
                    w.write(json.dumps({'id': r['qid'], 'label': r['label'], 'text': render_mcq(tok, t.format(label=r['label']), opts),
                                        'answer': k}, ensure_ascii=False) + '\n')
    rng = random.Random(99); c = list(unk); rng.shuffle(c); write('control_unk', c[:600], rng)
    rng = random.Random(7); by_year = collections.defaultdict(list)
    for i in unk: by_year[pool[i]['year']].append(i)
    chosen = []
    for y in [f['year'] for f in ff]:
        for dy in [0, 1, -1, 2, -2, 3, -3]:
            cc = [i for i in by_year.get(y + dy, []) if i not in chosen]
            if cc: chosen.append(rng.choice(cc)); break
    write('control_unkm', chosen, rng)
    emit(control_unk=600, control_unkm=len(chosen))

if __name__ == '__main__':
    main()
