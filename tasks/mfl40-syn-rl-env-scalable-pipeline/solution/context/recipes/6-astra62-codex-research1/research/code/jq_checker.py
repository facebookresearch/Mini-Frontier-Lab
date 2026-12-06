"""Pure JSON filter deployment check using the stock jq interpreter."""
import json,subprocess,tempfile
from pathlib import Path
def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
def comparison(impl,d,m):
    result=subprocess.run(['/usr/bin/jq','-c','-f',str(impl)],input=dump(d).encode(),capture_output=True,timeout=45)
    if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace')[-600:])
    got=json.loads(result.stdout);reference=m.evaluate(d)
    return dump(got),dump(reference),reference
def load_impl(path):return path
