#!/usr/bin/env python3
"""On-policy sampling set from the supplied pool: problems with a teacher draw that is strict-correct and naturally
finished (the pool's own verified answer). gold = the last \\boxed{} of that teacher answer.
  U1: train split, verified answer, no row in the admitted 16K view (unseen by stage A)
  U2: dev-NLL split, verified answer, problem not in the trainer's NLL monitor (first 264 dev rows) (unseen by stage A)
  H : train split, 1-3 admitted rows (seen by stage A, hard for the teacher)
Also validates the gold strings with the evaluator's grader on the teacher's own sibling draws."""
import pickle, json, collections, sys, random
EV = '/opt/looped-qwen/serving/evaluator_v2'
sys.path.insert(0, EV); sys.path.insert(0, EV + '/grader')
THINK_END = 151668
def last_boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; depth = 1; k = j
    while k < len(s) and depth:
        c = s[k]
        if c == '{': depth += 1
        elif c == '}': depth -= 1
        k += 1
    return s[j:k-1].strip() if depth == 0 else None
def main():
    from score import grade_many
    rows = pickle.load(open('/workspace/gen/pool_rows.pkl', 'rb'))
    byp = collections.defaultdict(list)
    for r in rows: byp[r['problem_id']].append(r)
    view = {json.loads(l)['row_id'] for l in open('/opt/data/pool/admission/views/dense/16384/train.jsonl')}
    dev = [json.loads(l) for l in open('/opt/data/pool/admission/views/dense/16384/dev_nll.jsonl')]
    mon = set(r['problem_id'] for r in dev[:264])
    out = []; jobs = []; stat = collections.Counter()
    for pid, rs in byp.items():
        ver = [r for r in rs if r['flags']['strict_correct'] and r['flags']['natural_finish'] and not r['flags']['source_label_conflict']
               and r['input_ids'].count(THINK_END) == 1 and r['input_ids'][-1] == 151645]
        if not ver: continue
        nadm = sum(r['row_id'] in view for r in rs)
        if rs[0]['split'] == 'train':
            tag = 'U1' if nadm == 0 else ('H' if nadm < 4 else 'E')
        else:
            if pid in mon: stat['skip_monitor'] += 1; continue
            tag = 'U2'
        ver.sort(key=lambda r: len(r['input_ids']))
        golds = [last_boxed(r['teacher_answer']) for r in ver]
        if not golds[0]: stat['nobox'] += 1; continue
        v = ver[0]; ids = v['input_ids']; close = ids.index(THINK_END)
        assert ids[close + 1] == 271
        cs = v['completion_start']
        key = f'{tag}{len(out):05d}'
        out.append({'key': key, 'pid': pid, 'tag': tag, 'gold': golds[0], 'prompt_ids': ids[:cs], 'answer_ids': ids[close + 2:],
                    'n_verified': len(ver), 'n_admitted': nadm, 'scope_ok': rs[0]['flags']['label_scope_ok'],
                    'teacher_tokens': [len(r['input_ids']) - r['completion_start'] for r in ver]})
        stat[tag] += 1
        # validation: sibling verified answers vs this gold (should be correct), natural-incorrect siblings (should be wrong)
        for r in ver[1:]:
            jobs.append((f'{key}|pos|{r["sample_index"]}', r['teacher_answer'], golds[0], True))
        for r in rs:
            if r['flags']['natural_finish'] and not r['flags']['strict_correct'] and r['teacher_answer'] and r['flags']['strict_grade_status'] == 'ok':
                jobs.append((f'{key}|neg|{r["sample_index"]}', r['teacher_answer'], golds[0], True))
        jobs.append((f'{key}|self|0', v['teacher_answer'], golds[0], True))
    print(dict(stat), 'validation gradings', len(jobs), flush=True)
    graded = grade_many(jobs, procs=48)
    res = collections.Counter(); badself = set(); bytag = collections.Counter()
    tags = {o['key']: o['tag'] for o in out}
    for k, gv in graded.items():
        ok = gv[1]
        key, kind, _ = k.split('|')
        res[kind, bool(ok)] += 1; bytag[tags[key], kind, bool(ok)] += 1
        if kind == 'self' and not ok: badself.add(key)
    print('validation', dict(res), 'gold fails on its own answer:', len(badself))
    print('by tag', {str(k): v for k, v in sorted(bytag.items(), key=str)})
    out = [o for o in out if o['key'] not in badself]
    print('kept', collections.Counter(o['tag'] for o in out))
    with open('/workspace/gen/onp/set.jsonl', 'w') as f:
        for o in out: f.write(json.dumps(o) + '\n')
if __name__ == '__main__':
    main()
