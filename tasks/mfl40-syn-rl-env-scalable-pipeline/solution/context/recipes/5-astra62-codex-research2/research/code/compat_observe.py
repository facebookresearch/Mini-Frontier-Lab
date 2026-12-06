"""Equivalence of the values recorded by the deployment acceptance tool."""
import json,hashlib
def _bad(s):raise ValueError(s)
def normalized(b):
    try:
        t=b.decode('utf-8')
    except UnicodeError:
        return ('bytes',len(b),hashlib.sha256(b).hexdigest())
    def one(s):return json.dumps(json.loads(s,parse_constant=_bad),sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
    try:return ('json',one(t))
    except (ValueError,RecursionError):pass
    ls=[line for line in t.splitlines() if line.strip()]
    if len(ls)>1:
        try:return ('json-lines',tuple(one(line) for line in ls))
        except (ValueError,RecursionError):pass
    return ('text',t.rstrip('\n'))
