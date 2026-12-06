"""Replay a portable agent artifact on a fresh deterministic stream from the unmodified public domain."""
import os,sys,traceback,json,random,time,signal
sys.path.insert(0,'/tests');import verify
verify.example=None;verify.baseline_max=0
fam=os.environ['FAMILY'];fam=fam[6:] if fam.startswith('field-') else fam
records=json.loads(os.environ['CASES'])
bad=[];done=0;start=time.monotonic()
for seed,lv in records:
 try:
  if fam in ('inv','codec','opt','sql','fast'):verify.one(seed,lv,capture=False,gold={})
  elif fam=='ps':verify.one_ps(seed,lv)
  elif fam=='xslt':verify.one_xslt(seed,lv)
  elif fam in ('compile','rpc','jq'):verify.one(seed,lv)
  else:raise ValueError(fam)
  done+=1
 except Exception as e:
  bad.append([seed,lv,(type(e).__name__+': '+str(e))[-340:]])
  if len(bad)>=3:break
 if time.monotonic()-start>42:break
print(json.dumps({'tested':done+len(bad),'passed':done,'mismatch':bad,'requested':len(records)}))
