import pickle, json, re, collections
rows = pickle.load(open('/workspace/gen/pool_rows.pkl','rb'))
C = collections.Counter(); byp = collections.defaultdict(list)
for r in rows:
    if r['split']!='train': continue
    byp[r['problem_id']].append(r)
    if not r['views']['16384']['admitted']:
        C[tuple(sorted(r['flags'].get('rejections') or []))]+=1
for k,v in C.most_common(25): print(v,k)
print('problems',len(byp))
# label-scope rejected problems
rej=[p for p,rs in byp.items() if not rs[0]['flags'].get('label_scope_ok')]
print('label-scope rejected problems',len(rej))
import random
random.seed(3)
keys=set()
for r in rows[:1]:
    print(sorted(r.keys())); print(r['flags'])
for p in random.sample(rej,6):
    rs=byp[p]
    print('=====',p,'cohort',rs[0].get('source_cohort'))
    print('PROBLEM:',rs[0]['problem'][:500].replace('\n',' '))
    for r in rs:
        f=r['flags']
        print('  draw',r['sample_index'],'nat',f.get('natural_finish'),'ceil',f.get('ceiling_hit'),'strict',f.get('strict_correct'),f.get('strict_grade_status'),'maj',f.get('majority_count'),f.get('unique_majority_member'),'rej',f.get('rejections'),'| ANS:',(r.get('teacher_answer') or '')[-160:].replace('\n',' '))
