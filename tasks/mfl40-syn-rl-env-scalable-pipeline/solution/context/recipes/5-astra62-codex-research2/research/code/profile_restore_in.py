"""Reject any repair that changes a successful original field job; rerun the specific exception on its actual seed."""
from pathlib import Path
import sys,json,time,random,os,copy
sys.path.insert(0,'/src');import original,profiles,semantics
sel=json.loads(Path('/examples').read_text());lev=int(os.environ['MAX_LEVEL']);action=os.environ['ACTION'];canon=lambda j:json.dumps(j,ensure_ascii=True,allow_nan=False,separators=(',',':'),sort_keys=True)
if action=='anchors':
 anchors={};fail=[]
 for k in range(1,lev+1):
  for s in range(128):
   try:j=original.make(s,k);canon(semantics.compute(json.loads(canon(j))))
   except Exception:continue
   anchors[k]=s;break
  assert k in anchors,('no anchor',k)
 for plan in sel:
  for key,s,k in plan:
   try:original.make(s,k)
   except ValueError as e:
    if 'empty range' in str(e):fail.append((s,k,str(e)))
 assert fail,'the reported reference failure was not an empty producer interval';print(json.dumps(dict(anchors=anchors,fail=fail)));raise SystemExit
r=random.Random(3224936);jobs=[(v[1],v[2]) for a in sel for v in a]+[(r.randrange(1<<63),1+i%lev) for i in range(512)];good=0;fixed=0;effects=set();start=time.process_time()
for s,k in jobs:
 try:old=original.make(s,k);oid=canon(old)
 except ValueError as e:
  if 'empty range' not in str(e):raise
  oid=None
 new=profiles.make(s,k);nid=canon(new);assert nid==canon(profiles.make(s,k));v=canon(semantics.compute(json.loads(nid)));effects.add(nid)
 if oid is None:fixed+=1
 else:assert oid==nid,'changed a previously defined seed';good+=1
 if time.process_time()-start>20:break
assert good>=24 and fixed and len(effects)>=8
print(json.dumps(dict(original_success_unchanged=good,empty_ranges_rescued=fixed,distinct=len(effects))))
