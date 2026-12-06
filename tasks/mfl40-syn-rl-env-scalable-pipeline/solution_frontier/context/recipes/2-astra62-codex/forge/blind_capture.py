from pathlib import Path
import base64,json,sys,traceback
sys.path.insert(0,"/tests")
from verify import exercise,equivalent
from probes import probes
results=[]
def encode(x):
    if isinstance(x,(bytes,bytearray)):return {"base64":base64.b64encode(x).decode()}
    raise TypeError(type(x))
for c in probes():
    step=dict(args=c.get('args',[]),stdin=c.get('stdin',''),out='json')
    fixture=dict(name=c.get('name',''),files=c.get('files',{}),steps=[step])
    try:
        got=exercise(fixture)[0]['stdout']
        agreed=equivalent(got,json.loads(json.dumps(c['want'])))
    except Exception as exc:
        got={'execution_failure':str(exc)[-900:]};agreed=False
    results.append(dict(case=c,got=got,agreed=agreed))
print(json.dumps(results,default=encode))
