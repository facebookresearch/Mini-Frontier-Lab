"""Isolated, independent concrete counterexamples to specific first-pass quality objections. Not a blanket quality label."""
from live import *
from samplefacts import base
import concurrent.futures as F
REPORT=R/'native-objections';REPORT.mkdir(exist_ok=True)
PH="""import os,sys,json,subprocess
from pathlib import Path
sys.path[:0]=['/work','/private'];import model
s=os.environ['CANDIDATE_NAME'];n=0
def probe(x,w):
 global n
 assert model.valid_job(x)
 y=model.evaluate(x)
 actual=json.loads(subprocess.check_output(['/usr/local/bin/'+s],input=json.dumps(x).encode(),timeout=15))
 assert y==w==actual,(x,y,w,actual)
 n+=1
"""
J={
'postage-lock-coalitions':(PH+"""
import itertools
for arr in itertools.product(((1,1),(2,1),(2,3),(3,2)),repeat=4):
 x=dict(quorum=2,contributors=[list(q) for q in arr]);w=[]
 for i,(g,b) in enumerate(arr):
  a=0
  for z in range(i+1):
   for ids in itertools.combinations(range(i),z):
    groups=[arr[j][0] for j in ids]+[g];sw=sum(arr[j][1] for j in ids)
    a+=len(set(groups))==len(groups) and sw<2<=sw+b
  w.append(a)
 probe(x,w)
probe(dict(quorum=2,contributors=[[1,1],[1,1],[1,1]]),[0,0,0])
""",'A negative reviewer predicted one decisive set for a third repeated group member. All three actual counts are zero. The independent reference for additional cases uses combinations and explicitly checks unique groups.'),
'switchboard-phase-history':(PH+"""
for n in (1,2,4):
 for u in range(n):
  ev=[['?',u,u],['+',73,u,u,1],['?',u,u],['-',73],['?',u,u],['w',u,3,1009],['?',u,u],['+',73,u,u,0],['?',u,u],['-',73],['?',u,u]]
  a=pow(2,n-1,1009);x={'n':n,'events':ev}
  probe(x,[[a,0,0,a],[0]*4,[a,0,0,a]]+[[3*a%1009,0,0,0]]*3)
""",'A contradictory self-link zeros the report only while it is active. The DFS restores its saved scalar bad counter as well as the changed arrays on every return. The probe removes and reuses the ID and also replaces a weight by a multiple of 1009.'),
'editor-branch-palindrome-audit':(PH+"""
from itertools import product
words=[''];ed=[]
for k in range(1,5):
 for w in map(''.join,product('ab',repeat=k)):
  ed.append([words.index(w[:-1]),w[-1]]);words.append(w)
# Add two sibling copies of the same string and one deeper child.
for p,c in ((1,'a'),(1,'a'),(len(words),'b')):
 ed.append([p,c]);words.append(words[p]+c)
read=[[i,j] for i in range(len(words)) for j in range(len(words))]
def pal(z):return z==z[::-1]
def ref(u,v):
 a,b=words[u],words[v];p=[a[i:j] for i in range(len(a)) for j in range(i+1,len(a)+1) if pal(a[i:j])]
 common=[len(a)-i for i in range(len(a)) if pal(a[i:]) and b.endswith(a[i:])]
 return [len(set(p)),sum(len(h)**2 for h in p),max(common,default=0),sum(common)]
probe(dict(edits=ed,reads=read),[ref(i,j) for i,j in read]);n=len(read)
""",'All pairs of binary words up to length four plus repeated sibling spellings are exercised. The independent oracle takes actual suffix strings and compares their spelling, including equal length with different letters.'),
'trace-motif-receipts':(PH+"""
import itertools
for base in ('ab','aab','baa','abc',''):
 ns=[['text',base],['rev',0],['rep',1,4],['join',0,2],['rev',3]]
 txt=base+base[::-1]*4;seqs=[base,base[::-1],base[::-1]*4,txt,txt[::-1]]
 for pats in [('A','ABA','AAB','ab'),('AB','AAA','aA','aBc')]:
  reads=[];want=[]
  for idx in (1,2,3,4):
   for j,p in enumerate(pats):
    m=j+1;r=(idx+j)%m;read=[idx,p,m,r];pos=[]
    for z in range(r,len(seqs[idx])-len(p)+1,m):
     sub=seqs[idx][z:z+len(p)];v=[(c,k) for c,k in zip(p,sub) if c.isupper()]
     if all(a.isupper() or a==b for a,b in zip(p,sub)) and all((a==c)==(b==d) for a,b in v for c,d in v):pos.append(z)
    reads.append(read);want.append([len(pos),min(pos,default=-1),max(pos,default=-1),sum(pos)])
  probe(dict(nodes=ns,reads=reads),want)
""",'The alleged combination of repeated/reversed/joined nodes is exercised with actual asymmetric texts, zero lengths, repeated variables, different variables and literal/variable overlap. An independently expanded string oracle enforces binding equivalence pairwise.'),
'resource-overlay-copy-directory':("""
import itertools,sys,os
sys.path[:0]=['/work','/private'];import host,model
n=0
for order in itertools.permutations((0x11,0x22,0x33,0x44)):
 case=[[['a','same',1,[v]]] for v in order];case[0].append(['a','aardvark',1,[0xCC]]);case[-1].append(['a','zzz',1,[0xDD]])
 assert model.valid_job(case);y=host.inspect('/work/layout.ld',case)
 assert y==model.expected(case);d=y['sections']['.bank_a']['data'];assert bytes.fromhex(d)[:7]==bytes([0xA1,0xCC,*order,0xDD])
 assert [y['symbols'][f'resource_{i}_0'] for i in range(4)]==[0x600002+i for i in range(4)]
 n+=1
""",'The pinned GNU ld implements stable input-file order within equal section names. The section prefix is constant within each bank, so full-name ordering compares exactly the key. All 24 orderings of four distinct same-key payloads are checked by bytes and addresses.'),
'plugin-table-retention-roots':("""
import sys,itertools
sys.path[:0]=['/work','/private'];import host,model
n=0
for root in ([],[['node','b']],[['register','b']],[['node','b'],['node','b']]):
 for first in ('resident','lazy'):
  case={'roots':root,'plugins':[['a',first,9,71,[]],['b','lazy',8,73,[['node','c']]],['c','lazy',1,74,[['node','b']]]]}
  assert model.valid_job(case);got=host.inspect('/work/layout.ld',case);expect={'loader_entry'}
  if first=='resident':expect|={'register_a','node_a'}
  if root:expect|={'node_b','node_c'}
  if root and root[0][0]=='register':expect.add('register_b')
  assert set(got['symbols'])==expect and got==model.expected(case);n+=1
""",'A resident registration is itself a root. A disconnected resident is retained and a disconnected lazy record is not; node-vs-registration reachability and a mutual recursion are checked on eight ELF images.'),
}
WIN_BASE="""import sys,json
sys.path[:0]=['/work','/private'];import model,windowcheck
n=0
def run(rows,full,empty):
 global n
 for lo,hi,expected in ((-100,100,full),(100,101,empty)):
  v,sec=windowcheck.host('/work/windowstat.so',rows,1,lo,hi)
  assert all(type(x)==str and x==expected for x in v),[v,expected]
  assert model.metric(rows if lo<0 else [])==expected;n+=len(rows)
"""
J['tag-order-distance-spectrum']=(WIN_BASE+"""run([[10,-2,0],[1,3,1],[-1,0,0],[15,1,0],[1,4,0]],'2:65519:65519','0:0:0')""",'A compiled and dynamically loaded extension returns SQLite TEXT for both a nonempty, signed-moment frame and an empty one; the literal return type is checked. The solver sets the STAT_TEXT preprocessor flag when building the shared object.')
J['receipt-galley-reflow']=(WIN_BASE+"""run([[2,1,0],[0,9,2],[0,9,2]],'2:9:'+str((325*257+82)%65521),'0:0:0')""",'The ticket specifies SQLite TEXT; INTEGER refers to the three arguments. A forced empty line and an overflowing second word give the independently computed TEXT result. Empty frames are also checked by type.')
J['meter-weighted-centile-deviation']=("""
from pathlib import Path
import sys
sys.path[:0]=['/work','/private'];import indexcheck,model
s={'initial':{'readings':[]},'stream':[['?',1,0],['put',1,1,12,3],['put',2,1,27,1],['?',1,0],['?',1,100],['revise',1,2,9,4],['?',2,50],['delete',2],['?',1,3]]}
p=Path('/work');results,met=indexcheck.test(model.SCHEMA,model.OPS,model.BASELINE,(p/'prepare.sql').read_text(),(p/'query.sql').read_text(),s,measure=True)
expected=[[None,0,0,0],[12,0,15,4],[27,3,45,4],[9,0,0,4],[None,0,0,0]]
assert [v['rows'] for v in results]==[[q] for q in expected];assert all(v['columns']==['centre','below','deviation','weight'] for v in results);assert met['max_read_callbacks']<240;n=len(results)
""",'The installed query gives a NULL centre on both an initially empty channel and one emptied by subsequent moves/deletes. Exact columns/SQLite types and the percentile endpoints were checked under the public callback budget.')
def run(s):
    p=R/'admitted'/s
    if (R/'nrepairpool'/s).is_dir():p=R/'nrepairpool'/s
    if not p.exists():return
    f=REPORT/(s+'.json');dg=digest(p)
    if f.exists():return
    import tempfile
    with tempfile.TemporaryDirectory(dir=R/'work') as x:
        q=Path(x);(q/'claim.py').write_text(J[s][0]+'\nprint(n)\n')
        m=method(s);img=base(m);cmd='set -eu\ncp -R /task/environment/work/. /work/\nsh /task/solution/solve.sh\npython3 /claim/claim.py'
        z=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=1250m','--pids-limit=40','--tmpfs','/tmp:rw,size=80m','--tmpfs','/work:rw,exec,mode=0755,size=45m','-e','PYTHONDONTWRITEBYTECODE=1','-e','CANDIDATE_NAME='+s,'-v',str(q)+':/claim:ro','-v',str(p)+':/task:ro','-v',str(p/'tests')+':/private:ro',img,'sh','-c',cmd],capture_output=True,timeout=150)
    if z.returncode:print('PROBEERR',s,z.stderr.decode()[-450:],flush=True);return
    evidence=dict(s=s,dg=dg,count=int(z.stdout.strip().splitlines()[-1]),observation=J[s][1],q=read(R/'qstraight'/s/(dg+'.json'),{}))
    js(f,evidence);print('PROBEREFUTED',s,evidence['count'],flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(9) as ex:list(ex.map(run,J))
