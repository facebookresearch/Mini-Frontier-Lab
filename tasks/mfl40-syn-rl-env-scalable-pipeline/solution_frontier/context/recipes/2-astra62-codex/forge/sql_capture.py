import sys
sys.path.insert(0,"/tests")
from verify import SCRIPT,HERE,exercise,cases,random,json
sql=SCRIPT.read_text()
schema=(HERE/"schema.sql").read_text()
random.seed(938471)
expected=[]
demo=None
for i,fixture in enumerate(cases()):
    if not i:demo=fixture
    try:
        expected.append(exercise(fixture,schema,sql))
    except Exception as e:
        raise RuntimeError(f"case {i} {fixture.get('name','')}: {e}") from e
if len(expected)<6 or len(set(json.dumps(x,sort_keys=True) for x in expected))<3:
    raise ValueError("Too few distinct database fixtures")
print(json.dumps(dict(expected=expected,demo=demo),allow_nan=False))
