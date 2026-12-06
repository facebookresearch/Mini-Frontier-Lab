from pathlib import Path
import json,math,collections,ast,re,time
from sample import read
from pack import R
# Engineering priors, expressed as pseudo-observations for the probability of a wrong finished submission.
# Small sample native families may change substantially as complete trajectories arrive.
PRIOR={'codec':.055,'inv':.14,'opt':.19,'bank':.075,'mathbank':.10,'sql':.18,'fast':.14,'xslt':.22,'compile':.27,'rpc':.26,'manual':.50,'ps':.48,'jq':.42,'sqlvm':.63,'bridge':.63,'synth':.58,'qualification':.58,'diagnose':.57,'releng':.60,'archive':.76,'scan':.67,'stress':.62,'campaign':.61,'repo':.70,'fieldbook':.77,'coupled':.70,'campaign-long':.68}
def famprior(f):return PRIOR.get(f,min(.65,PRIOR.get(f[6:],.22)+.12) if f.startswith('field-') else .30)
def duplicates():
 parent={}
 def find(n):
  parent.setdefault(n,n)
  while n!=parent[n]:parent[n]=parent[parent[n]];n=parent[n]
  return n
 for p in [*(R/'near').glob('*.json'),*(R/'near2').glob('*.json'),*(R/'nearq').glob('*.json')]:
  q=read(p)
  if q.get('same'):
   a,b=find(q['a']),find(q['b']);parent[b]=a
 return {k:find(k) for k in parent}
def geth(d,name,h):
 v=read(R/d/(name+'.json'))
 return v if v.get('hash')==h else {}
def qverdict(n,h):
 late=geth('lateqa',n,h)
 if late.get('ok') is False:return False,{},late
 diagnostic=read(R/'diagnostic-crosswalk'/n/h/'review.json')
 if diagnostic.get('verdict')=='needs_documentation':return False,{},diagnostic
 old=read(R/'old-compat'/n/(h+'.json'))
 if old.get('hash')==h and old.get('ok') is False:return False,{},old
 ln=read(R/'lineage'/n/(h+'.json'))
 if ln.get('hash')==h and ln.get('differing'):return False,{},ln
 q=geth('qa',n,h);cf=geth('confirm',n,h);deep=geth('spec2',n,h)
 b=geth('audit2',n,h);port=geth('portqa',n,h);demo=geth('demorun',n,h)
 for wf in (R/'witness-check'/n).glob(h+'-*.json'):
  w=read(wf)
  if w.get('hash')==h and w.get('decision')=='confirmed' and w.get('state')=='matches_release_prediction':return False,q,w
 x=geth('crossqa',n,h)
 if demo.get('ok') is False:return False,q,demo
 for dr,j in [('spec2',deep),('audit2',b),('portqa',port),('crossqa',x)]:
  if j.get('ok') is False:
   rv=read(R/'resolution'/n/(h+'-'+dr+'.json'))
   measured=read(R/'lineage-review'/n/(h+'-'+dr+'.json'))
   if rv.get('decision')!='overturn' and measured.get('fully_refuted') is not True:return False,q,j
 if q.get('ok') is False and not(cf.get('ok') is True and cf.get('kind')=='none' and not cf.get('issues')):return False,q,cf
 if late.get('ok') is True or any(read(R/'lineage-review'/n/(h+'-'+dr+'.json')).get('fully_refuted') is True for dr in ('spec2','audit2','portqa','crossqa')) or x.get('ok') or port.get('ok') or cf.get('ok') or deep.get('ok') or b.get('ok') or q.get('ok') or any(read(R/'resolution'/n/(h+'-'+dr+'.json')).get('decision')=='overturn' for dr in ('spec2','audit2','portqa','crossqa')):return True,q,(port or deep or b or x or cf)
 return None,q,deep
def branchscore(p,f):
 if f=='manual':
  s=(p/'solution/solve.sh').read_text();ins=(p/'instruction.md').read_text();return min(2.5,len(s)/10000+.00007*len(ins))
 if f in ('archive','repo','fieldbook'):
  sol=p/'solution/portable.py';return min(3.7,(sol.stat().st_size if sol.is_file() else 0)/6700)
 if f in ('scan','synth','coupled'):
  c=p/'environment/work/readback.c';return min(3.5,.8+max(0,(c.stat().st_size if c.is_file() else 0)-1250)/1950)
 if f=='bridge':return min(3,sum(f.stat().st_size for f in (p/'environment/work').glob('*.py'))/7500)
 try:
  files=[v for v in (p/'environment/work').glob('*.py') if v.name in ('semantics.py','runtime.py','service.py','compatibility.py','domain.py')]
  nodes=[n for v in files for n in ast.walk(ast.parse(v.read_text())) if isinstance(n,(ast.For,ast.If,ast.IfExp,ast.While,ast.FunctionDef,ast.Try,ast.comprehension))]
  return min(3.3,math.log1p(len(nodes))/2)
 except Exception:return .7
def scores(results):
 z=collections.defaultdict(collections.Counter)
 for (n,h),rr in results.items():
  st=read(R/'stats'/(n+'.json'));f=st.get('fam','?')
  for k,s in rr:
   if k==1 and s in ('S','F'):z[f][s]+=1
 table={};out=[]
 for af in (R/'adm').glob('*.json'):
  n=af.stem;p=R/'cand'/n
  ad=read(af);h=ad.get('hash');st=read(R/'stats'/af.name)
  if not p.is_dir() or not ad.get('ok') or not h or st.get('hash')!=h:continue
  valid,q,c=qverdict(n,h);v=geth('probe',n,h)
  if valid is False or v.get('ok') is False or geth('aged',n,h).get('ok') is False or geth('scope',n,h).get('ok') is False:continue
  fam=st['fam'];core=st.get('core',n);samp=results.get((n,h),[]);S=sum(s=='S' for k,s in samp);F=sum(s=='F' for k,s in samp)
  b=read(R/'blind'/n/(h+'.json'));pr=famprior(fam);g=z[fam];cnt=g['S']+g['F']
  # Shrink completed-only family frequency: fast finishers are overrepresented among rolling cohorts.
  eff=min(15,.40*cnt);rate=(6*pr+(eff*g['F']/cnt if cnt else 0))/(6+eff)
  odds=math.log((rate+.012)/(1.012-rate))
  cov=geth('rank',n,h)
  if cov and fam in ('archive','manual','sqlvm','ps','jq','repo','fieldbook'):
   strength=math.log1p(cov.get('both',0))+.35*math.log1p(cov.get('new_decision_edges_after_four',0))+.22*math.log1p(cov.get('functions',0))
   odds+=max(-.7,min(.8,.34*(strength-3.5)))
  if fam=='campaign':
   control=geth('control-probe',n,h)
   if control.get('total') and control['solved']==control['total']:
    peak=max((r.get('calls',0) for r in control['records']),default=0);odds-=3.1 if peak<1800 else 1.65
   elif control.get('solved',0)>=6:odds-=.9
  if fam=='coupled' and st.get('peeled')==0:odds+=.42
  if fam=='campaign-long' and st.get('dfs_failed',0)>=2:odds+=.42
  if st.get('archive_docs'):odds+=.13
  if fam=='fieldbook' and st.get('changed_records',0)>=2:odds+=.14
  if fam=='archive' and not st.get('archive_docs'):odds-=.45
  if st.get('extended'):odds+=.35
  if fam=='repo' and st.get('baseline_diff',0)>=8:odds+=.37
  if st.get('separation'):odds+=.69
  if fam=='stress' and st.get('outside_budget',0)>=2:odds+=.22
  if b.get('state')=='fail' and fam!='archive':odds+=.72
  if b.get('state')=='pass':odds-=1.10
  if any(read(x).get('state')=='passes_exact_original_verifier' for x in (R/'partial-replay'/n/h).glob('*.json')):odds-=1.45
  nhard=q.get('hard',3)
  if c.get('hard'):nhard=(nhard+c['hard'])/2
  odds+=.20*(nhard-3) + .33*(branchscore(p,fam)-1.4)
  wrap=read(R/'wrapper-proof'/n/(h+'.json'))
  if wrap.get('status')=='pass':odds-=5.2
  elif v.get('wrapper_likely') and wrap.get('status')!='fail':odds-=3.9
  if fam=='repo' and st.get('confirmed_handoffs',0)>=4:odds+=.17
  if fam=='manual' and st.get('audit_diagnostics_clarified'):odds+=.22
  odds+=1.60*F-.95*S
  pf=1/(1+math.exp(-odds))
  # Ranking model, not a prediction of a grader outcome; slight bonus to tasks with verified facts.
  value=(1-(1-pf)**4-4*pf*(1-pf)**3)*(.95 if valid is True else (.61 if fam=='manual' else .81))
  value+=.022*(valid is True)+.009*bool(v.get('ok'))+.001*int(h[:4],16)/65536
  if valid is True and st.get('audit_diagnostics_clarified') and st.get('oracle_repairs',0)>=2:value+=.095
  if valid is True and st.get('dispatch_fix') and st['dispatch_fix'].get('new_compatibility',{}).get('different')==[]:value+=.075
  if valid is True and st.get('batch_separation'):value+=.105
  if F>=2:value+=.15
  if S>=3:value*=.30
  out.append((value,n,h,p,core,fam,S,F,valid,b.get('state'),pf))
 return sorted(out,reverse=True)
