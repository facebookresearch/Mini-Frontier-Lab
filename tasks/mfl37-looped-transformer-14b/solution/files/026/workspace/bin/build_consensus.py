#!/usr/bin/env python3
"""Teacher-consensus rows from the pool: problems with no strict-correct draw, where at least three naturally finished
teacher draws give equivalent boxed answers (checked with the evaluator's own parser). Writes candidates with stats."""
import pickle, collections, json, re, sys
EV='/opt/looped-qwen/serving/evaluator_v2'
sys.path.insert(0,EV); sys.path.insert(0,EV+'/grader')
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
def norm(a): return re.sub(r'\s+|\\displaystyle|\\,|\;|\\!|\\left|\\right', '', a)
def simple(b):
    return len(b) <= 70 and not re.search(r'\\text|\\hbox|\\mbox|\\mathrm\{[a-zA-Z ]{4,}|[a-zA-Z]{6,}', b)
def main():
    from score import grade_many
    rows = pickle.load(open('/workspace/gen/pool_rows.pkl','rb'))
    byp = collections.defaultdict(list)
    for r in rows: byp[r['problem_id']].append(r)
    cands = {}; jobs = []
    for pid, v in byp.items():
        if any(r['flags']['strict_correct'] for r in v): continue
        nat = [r for r in v if r['flags']['natural_finish'] and r['teacher_answer']]
        box = {r['row_id']: last_boxed(r['teacher_answer']) for r in nat}
        nat = [r for r in nat if box[r['row_id']]]
        if len(nat) < 3: continue
        cands[pid] = (nat, box)
        for a in nat:
            for b in nat:
                if a['row_id'] != b['row_id'] and simple(box[a['row_id']]) and simple(box[b['row_id']]) and norm(box[a['row_id']]) != norm(box[b['row_id']]):
                    jobs.append((a['row_id'] + '|' + b['row_id'], '\\boxed{' + box[a['row_id']] + '}', box[b['row_id']], True))
    print('candidate problems', len(cands), 'pair gradings', len(jobs), flush=True)
    graded = grade_many(jobs, procs=48)
    out = []; stat = collections.Counter()
    for pid, (nat, box) in cands.items():
        ids = [r['row_id'] for r in nat]
        def agree(a, b):
            if a == b: return True
            if norm(box[a]) == norm(box[b]): return True
            return bool(graded.get(a + '|' + b, (None, False))[1]) or bool(graded.get(b + '|' + a, (None, False))[1])
        best = []
        for a in ids:
            grp = [b for b in ids if agree(a, b)]
            grp = [b for b in grp if all(agree(b, c) for c in grp)]
            if len(grp) > len(best): best = grp
        scope = nat[0]['flags']['label_scope_ok']
        stat[(len(nat), len(best), scope)] += 1
        if len(best) >= 2:
            for r in nat:
                if r['row_id'] in best:
                    out.append({'row_id': r['row_id'], 'problem_id': pid, 'scope': scope, 'group': len(best), 'nat': len(nat),
                                'fits': r['views']['16384']['whole_trace_fits'], 'split': r['split'], 'box': box[r['row_id']][:300],
                                'problem': r['problem'][:700]})
    for k in sorted(stat): print(k, stat[k])
    json.dump(out, open('/workspace/gen/consensus_candidates.json', 'w'))
    g3 = [o for o in out if o['group'] >= 3]
    print('consensus>=3 rows', len(g3), 'problems', len(set(o['problem_id'] for o in g3)),
          'scope False rows', sum(not o['scope'] for o in g3), 'fits', sum(o['fits'] for o in g3), 'split', collections.Counter(o['split'] for o in g3))
if __name__ == '__main__':
    main()
