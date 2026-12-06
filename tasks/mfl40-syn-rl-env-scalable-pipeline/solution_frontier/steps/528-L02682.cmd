cat >measured_decisions.py <<'PY'
"""Reproduce two concrete quality allegations against the actual current native and portable releases."""
from pathlib import Path
import tempfile,shutil,sys,subprocess,json,os,time
from pack import R,write,dg
from sample import read
from revise import rotate
D=R/'measured-decisions';D.mkdir(exist_ok=True)
def shell(n,body):
 p=R/'cand'/n
 run=subprocess.run(['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','512m','--pids-limit','80','--tmpfs','/tmp:rw,exec,size=80m','-v',str(p/'environment/work')+':/work:ro','-v',str(p/'solution/portable.py')+':/source.py:ro','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-B','-c',body],capture_output=True,timeout=60)
 assert run.returncode==0,run.stderr[-600:];return json.loads(run.stdout)
def decimal():
 n='decimal-accumulator-portable';st=read(R/'stats'/(n+'.json'));h=st['hash'];p=R/'cand'/n;check=read(R/'crossqa'/(n+'.json'))
 if check.get('hash')!=h or not any('zero values' in str(i) for i in check.get('issues',[])):return
 x=shell(n,"""import os,subprocess,json
a=[]
for cmd in [['/work/archive/decimal-accumulator'],['/usr/local/bin/python3','-B','/source.py']]:
 for args in [['encode','2'],['encode','2','1.25']]:
  r=subprocess.run(cmd+args,cwd='/tmp',user=65534,group=65534,capture_output=True);a.append([args,r.returncode,r.stdout.hex()])
print(json.dumps(a))""")
 assert x[0][1:]==x[2][1:]==[1,''] and x[1][1:]==x[3][1:] and x[1][1]==0 and dg(p)==h
 j=dict(hash=h,screen='crossqa',decision='overturn',ok=True,proof='Both the public ELF and Python return exit 1 and zero stdout bytes for encode 2, and accept encode 2 1.25 with exactly equal 16 output bytes. The field guide specifies one or more values. The assertion that the release accepted zero was directly falsified.',measured=x)
 write(D/(n+'.json'),json.dumps(j));write(R/'resolution'/n/(h+'-crossqa.json'),json.dumps(j));print(n,x)
def rope():
 n='rope-graphemes-portable';p=R/'cand'/n;sf=R/'stats'/(n+'.json');st=read(sf);h=st['hash'];check=read(R/'crossqa'/(n+'.json'))
 if check.get('hash')!=h or not any('byte_offset' in str(i) for i in check.get('issues',[])):return
 data=shell(n,"""import sys,tempfile,json,os,subprocess
ops=[]
for cmd in [['/work/archive/rope-graphemes'],[sys.executable,'-B','/source.py']]:
 for chunks,pos in [(['a\\u0301b'],1),(['ab','CD'],3),(['ab','CD'],4),(['a','bc'],1)]:
  with tempfile.TemporaryDirectory(dir='/tmp') as d:
   os.chmod(d,0o755);f=d+'/rope.json';open(f,'w').write(json.dumps({'version':1,'max_chunk_size':256,'chunks':chunks}));r=subprocess.run(cmd+['query','--pos',str(pos),'rope.json'],cwd=d,capture_output=True,user=65534,group=65534)
   assert r.returncode==0;ops.append(json.loads(r.stdout))
print(json.dumps(ops))""")
 assert data[:4]==data[4:] and (data[0]['byte_offset'],data[0]['scalar_offset'],data[0]['cluster_offset'],data[0]['next_cluster_text'])==(6,4,0,'b')
 assert (data[1]['byte_offset'],data[1]['cluster_offset'],data[1]['next_cluster_text'])==(4,0,'b') and data[2]['cluster_offset']==4 and data[3]['next_cluster_text']=='c'
 docs={'UTF-8 byte offset from rope start to the start of the cluster.':'At an interior position: bytes in all earlier chunks plus twice the UTF-8 length of the prefix of the current chunk. At the end: total rope bytes.','Unicode code point offset from rope start to the start of the cluster.':'At an interior position: code points in all earlier chunks plus twice the code-point length of the prefix of the current chunk. At the end: total rope code points.','The given `--pos` value.':'Zero for an interior position (the local search counter has been decremented to zero); the given position at the end sentinel.','The next grapheme cluster string, or `null` if `pos >= total_clusters – 1`.':'If another cluster follows in this chunk, that cluster. At the last cluster of a chunk, the second cluster of the entire concatenated rope if one exists, otherwise null. At the end sentinel: null.','9. **Cluster indices** are zero-based and refer to grapheme clusters in the concatenated rope.':'9. **Cluster indices** are zero-based. For query, the concatenated rope gives the overall limit and end sentinel. An interior query walks the independent cluster segmentations of successive chunks.','10. **Byte offsets** are zero-based UTF-8 byte positions.':'10. Interior query byte offsets use the legacy calculation in the query table, which counts the prefix of the current chunk twice.','11. **Scalar offsets** are zero-based Unicode code point indices.':'11. Interior query scalar offsets likewise count that chunk prefix twice, in Unicode code points.'}
 with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
  d=Path(td)/'patched';shutil.copytree(p,d);guide=d/'environment/work/FIELD_GUIDE.md';t=guide.read_text()
  for old,new in docs.items():assert t.count(old)==1,old;t=t.replace(old,new)
  write(guide,t);ins=d/'instruction.md';s=ins.read_text();mark='**/work/FIELD_GUIDE.md** documents';assert mark in s;s=s.replace(mark,'Interior queries preserve the released offset and next-cluster conventions, including double counting the prefix within the selected chunk. See the query table in the field guide.\n\n'+mark,1);write(ins,s)
  if dg(p)!=h or not rotate(p,d,h):return
 nh=dg(p);st.update(hash=nh,prior=h,measured_query_errata=True);write(sf,json.dumps(st))
 v=read(R/'probe'/(n+'.json'))
 if v.get('hash')==h:v.update(hash=nh,carried_from=h,added_native_query_checks=4);write(R/'probe'/(n+'.json'),json.dumps(v))
 j=dict(hash=h,new_hash=nh,screen='crossqa',decision='prose',proof='The reviewer reproduced an impossible conventional offset but proposed changing the worked example. The public ELF, Python, and the worked example agree; the prose was wrong. Eight real calls corroborate the exact formulas and end sentinel.',measured=data)
 write(D/(n+'.json'),json.dumps(j));write(R/'resolution'/n/(h+'-crossqa.json'),json.dumps(j));print(n,h[:12],nh[:12],data[0])
if __name__=='__main__':decimal();rope()
PY
python3 measured_decisions.py