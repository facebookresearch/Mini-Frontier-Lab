"""Exercise only the archived program on a legal, bounded transaction; reproduce one contested observable."""
from pathlib import Path
import json,sys,base64,os
sys.path.insert(0,'/tests');import verify
proposal=json.loads(Path('/proposal').read_bytes());f=proposal['transaction']
def payload(x):
 if isinstance(x,str):return x
 if set(x)=={'json'}:return json.dumps(x['json'],ensure_ascii=False)
 if set(x)=={'base64'}:return base64.b64decode(x['base64'],validate=True)
 raise ValueError('unrecognized fixture payload')
fs={}
for k,v in f.get('files',{}).items():
 p=Path(k);assert not p.is_absolute() and '..' not in p.parts and p.parts and len(k)<=190;fs[k]=payload(v)
s=[]
for step in f['steps']:
 assert len(step.get('args',[]))<=45 and all(type(a)==str and len(a)<3000 for a in step.get('args',[]))
 s.append(dict(args=step.get('args',[]),stdin=payload(step.get('stdin',''))))
assert 1<=len(s)<=6 and len(fs)<=40 and sum(len(a) for a in fs.values())<180000
verify.stage(True);obs=verify.run(dict(files=fs,steps=s),True);sel=proposal['select'];rec=obs[sel['step']];field=sel['field']
if field=='exit':value=rec[0]
elif field=='exists':value=sel['name'] in rec[2]
else:
 val=rec[1] if field=='stdout' else rec[2][sel['name']]
 if val[0]=='json':value=json.loads(val[1])
 elif val[0]=='json-lines':value=[json.loads(z) for z in val[1]]
 elif val[0]=='text':value=val[1]
 elif val[0]=='bytes':value=val[-1]
 else:value=list(val)
 for k in sel.get('path',[]):value=value[k]
op=sel.get('op','value')
if op=='length':value=len(value)
elif op=='contains':value=sel['needle'] in value
assert len(json.dumps(value))<25000
print(json.dumps(dict(value=value,exits=[a[0] for a in obs])))
