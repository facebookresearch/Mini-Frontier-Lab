"""Runs inside a container: validate extra fixtures against the reference, then run stored blind programs on them."""
import sys, json, base64, os, shutil, random, subprocess, re, importlib.util
sys.path.insert(0, "/tests")
import verify
from verify import exercise, equivalent
verify.COMMAND_TIMEOUT = 10
def enc(v):
    if isinstance(v, (bytes, bytearray, memoryview)): return {"__bytes_b64__": base64.b64encode(bytes(v)).decode()}
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v): raise TypeError("non-string key")
        if "__bytes_b64__" in v: raise TypeError("reserved key")
        return {k: enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [enc(x) for x in v]
    if v is None or isinstance(v, (str, bool, int)): return v
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")): raise TypeError("non-finite float")
        return v
    raise TypeError("unsupported " + type(v).__name__)
def install(src):
    shutil.copyfile(src, verify.PROGRAM); os.chmod(verify.PROGRAM, 0o755)
spec = importlib.util.spec_from_file_location("extra_cases", "/mine/extra_cases.py")
mod = importlib.util.module_from_spec(spec)
random.seed(4242)
spec.loader.exec_module(mod)
raw = list(mod.extra())
names = set(json.loads(open("/mine/names.json").read()))
errors = []; good = []
install("/mine/ref.py")
for c in raw[:30]:
    try:
        if not isinstance(c, dict) or not isinstance(c.get("steps"), list) or not c["steps"]: raise ValueError("shape")
        name = str(c.get("name") or "")
        if not re.fullmatch(r"[a-z0-9_]{3,90}", name) or name in names: raise ValueError("name " + name[:40])
        for s in c["steps"]:
            if not isinstance(s, dict): raise ValueError("step shape")
            s.pop("expect", None)
        e = enc(c)
        if len(json.dumps(e)) > 40000: raise ValueError("too large")
        o1 = exercise(c); o2 = exercise(c)
        j1 = json.dumps(o1, sort_keys=True, allow_nan=False)
        if j1 != json.dumps(o2, sort_keys=True, allow_nan=False): raise ValueError("nondeterministic")
        if len(j1) > 60000: raise ValueError("large output")
        names.add(name); good.append((c, e, json.loads(j1)))
    except subprocess.TimeoutExpired: errors.append("timeout")
    except Exception as ex: errors.append(str(ex)[:160])
results = {}
for f in sorted(os.listdir("/mine/solvers")):
    install("/mine/solvers/" + f)
    row = []
    for c, e, o in good:
        try: ok = bool(equivalent(exercise(c), o))
        except subprocess.TimeoutExpired: ok = False
        except Exception: ok = False
        row.append(ok)
    results[f] = row
print("MINEREPORT " + json.dumps(dict(cases=[e for _, e, _ in good], expected=[o for _, _, o in good], results=results, errors=errors, n_raw=len(raw))))
