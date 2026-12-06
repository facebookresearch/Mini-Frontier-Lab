"""Exhaustive source/target behavioral equivalence over the public operating profile."""
import json,copy
def dump(x):return json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def certify(source,art,m):
    if not m.valid(source,art):raise ValueError('invalid target artifact')
    n=0
    for q in m.queries(source):
        exp=m.interpret(source,copy.deepcopy(q))
        act=m.execute(copy.deepcopy(art),copy.deepcopy(q))
        if dump(exp)!=dump(act):raise ValueError('q='+str(q)[:150]+' want='+str(exp)[:200]+' got='+str(act)[:200])
        n+=1
    return n
