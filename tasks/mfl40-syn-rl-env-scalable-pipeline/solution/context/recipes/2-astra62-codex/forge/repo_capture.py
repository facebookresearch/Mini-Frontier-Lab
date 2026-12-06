import json,sys
sys.path.insert(0,"/tests")
from verify import measure
out=measure()
if len(out)<6 or len(set(json.dumps(v,sort_keys=True) for _,v in out))<3:
    raise ValueError("Need distinct consumer observations on several independent fixtures")
print(json.dumps(out,allow_nan=False))
