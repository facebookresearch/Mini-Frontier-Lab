import sys
sys.path.insert(0,"/tests")
from verify import exercise, cases, raw, random, json, base64
def pack(x):
    return base64.b64encode(raw(x)).decode("ascii")
def example(fixture):
    return dict(files={k:pack(v) for k,v in fixture.get("files",{}).items()},
                steps=[dict(s,stdin=pack(s.get("stdin",""))) for s in fixture["steps"]])
random.seed(938471)
expected=[]
demo=None
small=[]
for i, fixture in enumerate(cases()):
    try:
        expected.append(exercise(fixture))
    except Exception as exc:
        raise RuntimeError(f"case {i} {fixture.get('name', '')}: {exc}") from exc
    if i and len(small)<3:
        item=example(fixture)
        if len(json.dumps(item))+len(json.dumps(expected[-1]))<6500:small.append([i,item])
    if not i:
        demo=example(fixture)
if len(expected)<8 or len(set(map(lambda v:json.dumps(v,sort_keys=True),expected)))<3:
    raise ValueError("Too few distinct fixtures or observable results")
print(json.dumps(dict(expected=expected,demo=demo,small=small),allow_nan=False))
