import os,sys,random,json,base64,subprocess
sys.path.insert(0,"/tests")
import verify
from verify import cases,exercise,raw,equivalent
def pack(x):return base64.b64encode(raw(x)).decode("ascii")
random.seed(938471)
family=os.environ["TASK_FAMILY"]
expected=[]
demo=None
if family=="perf": verify.COMMAND_TIMEOUT=9   # the fast reference must be comfortably inside the 25 s limit
for i,fixture in enumerate(cases()):
    if family=="source" and any("expect" not in s for s in fixture["steps"]):
        raise ValueError(f"Companion fixture {i} lacks independent logical stdout expectations")
    if not i:
        demo=dict(files={k:pack(v) for k,v in fixture.get("files",{}).items()},
                  steps=[dict(s,stdin=pack(s.get("stdin",""))) for s in fixture["steps"]])
    try:expected.append(exercise(fixture))
    except Exception as exc:raise RuntimeError(f"case {i} {fixture.get('name','')}: {exc}") from exc
if len(expected)<8 or len(set(json.dumps(v,sort_keys=True) for v in expected))<3:
    raise ValueError("Need at least 8 meaningful distinct inputs")
if family=="perf":
    checked=0; slow=False
    verify.COMMAND_TIMEOUT=25
    verify.PROGRAM="/work/baseline.py"
    random.seed(938471)
    for i,fixture in enumerate(cases()):
        try:result=exercise(fixture)
        except subprocess.TimeoutExpired:
            slow=True
            if checked>=6:break
            continue
        except Exception as exc:
            raise RuntimeError(f"Normative baseline failed case {i} {fixture.get('name','')}: {exc}") from exc
        if not equivalent(result,expected[i]):
            raise ValueError(f"Baseline and optimized program disagree at {i} {fixture.get('name','')}. Baseline: {str(result)[:400]}. Fast: {str(expected[i])[:400]}")
        checked+=1
    if checked<6:raise ValueError("Need six small fixtures cross-validated against baseline")
    if not slow:raise ValueError("Public baseline already solved every input within the 25s bound. Add genuinely large valid cases stressing the intended asymptotic gap.")
print(json.dumps(dict(expected=expected,demo=demo),allow_nan=False))
