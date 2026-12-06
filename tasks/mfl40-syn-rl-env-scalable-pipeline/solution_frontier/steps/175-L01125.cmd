cat > near.py <<'PY'
"""Screen most similar descriptions across independent parent ideas. Accept duplicates only after a mechanism comparison."""
from pathlib import Path
import time,math,json,re,sys,hashlib,itertools,collections,concurrent.futures
from pack import R,write
from sample import read
from api import chat
D=R/'near';D.mkdir(exist_ok=True)
STOP=set('the a at in all but if then else of as to by with and for from that be is every into without an exact output input json state compute public report return rows task fields match support include including where use write each using can multiple model engine need must when given between across through resulting should many named any work value data handling original known compute must which this not based determine where full supports correctly valid such examples variants order first file'.split())
def toks(x):
 words=[w for w in re.findall(r'[a-z0-9]{3,}',x.lower()) if w not in STOP]
 return [w[:-3] if w.endswith('ing') and len(w)>6 else w[:-1] if w.endswith('s') and len(w)>4 else w for w in words]
def materials():
 v={};sts=sorted((R/'stats').glob('*.json'))
 for f in sts:
  s=read(f);c=s.get('core',f.stem)
  if c in v:continue
  p=R/'cand'/f.stem
  if not (p/'instruction.md').is_file():continue
  info=read(R/'work'/(c+'.info')) or read(R/'work'/(f.stem+'.info'));idea=str(info.get('idea',c));intro=(p/'instruction.md').read_text()[:1300]
  intro=re.split(r'Implement \*\*|Write \*\*|The offline inspection client|The command is exercised|The supported job profile',intro)[0]
  v[c]=(idea,intro)
 return v
def sim_pairs(v):
 counts={};df=collections.Counter()
 for n,(idea,intro) in v.items():
  a=toks(idea);b=toks(n.replace('-',' '));d=toks(intro[:650])
  x=collections.Counter(a+a+b*4+d)
  x.update({'~'+w+'_'+u:2 for w,u in zip(a,a[1:])})
  counts[n]=x;df.update(x.keys())
 weights={k:math.log(1+len(v)/(1+c)) for k,c in df.items()};iv=collections.defaultdict(list)
 for n,x in counts.items():
  x={k:(1+math.log(c))*weights[k] for k,c in x.items() if df[k]>=2 and df[k]<max(25,.5*len(v))}
  norm=sum(a*a for a in x.values())**.5 or 1
  for k,c in x.items():iv[k].append((n,c/norm))
 scores=collections.Counter()
 for a in iv.values():
  for (n,x),(m,y) in itertools.combinations(a,2):
   key=tuple(sorted((n,m)));scores[key]+=x*y
 # Top near neighbors of each idea, plus every highly similar pair.
 by=collections.defaultdict(list)
 for (n,m),s in scores.items():
  if s>=.135:
   by[n].append((s,m));by[m].append((s,n))
 out=set()
 for n,ls in by.items():
  ls.sort(reverse=True)
  for i,(s,m) in enumerate(ls):
   if i<(4 if s>.20 else 2) or s>.48:out.add(tuple(sorted((n,m))))
 return sorted(((scores[k],*k) for k in out),reverse=True)
def key(a,b):return hashlib.sha256((a+'|'+b).encode()).hexdigest()[:24]
def batch(group,v):
 msg='Decide independently for each numbered pair whether they ask for the SAME CORE technical work with cosmetic changes of domain name, container, file format, output interface or minor parameters. An algorithmic primitive shared by otherwise substantially different workflows does not make them duplicates. State what the actual implementation must do for each and whether that core is nearly interchangeable. Use objective, rules and required algorithm, not shared words or template. Output only JSON {"pairs":[{"i":1,"same":true|false,"why":"specific core comparison in one sentence"}, ...]}.'
 data=[]
 for i,(score,a,b) in enumerate(group,1):
  data.append(f'{i}. A: {a}: {v[a][0]}\n{v[a][1][:530]}\nB: {b}: {v[b][0]}\n{v[b][1][:530]}')
 try:
  s,*_=chat([{'role':'system','content':msg},{'role':'user','content':'\n\n'.join(data)}],'d',3000,.1,False,json_mode=True)
  rows=json.loads(s)['pairs']
  for j in rows:
   i=j['i']-1;cs,a,b=group[i];assert type(j['same'])==bool
   write(D/(key(a,b)+'.json'),json.dumps(dict(a=a,b=b,cos=round(cs,3),same=j['same'],why=j.get('why',''))))
 except Exception as e:print('dedup error',str(e)[:190],flush=True)
def main():
 prev=None;seen=set()
 with concurrent.futures.ThreadPoolExecutor(14) as ex:
  pending={}
  while not (R/'NEAR_STOP').exists():
   pending={k:f for k,f in pending.items() if not f.done()};v=materials();sig=len(v)
   if sig!=prev:
    opts=sim_pairs(v);prev=sig;print(time.strftime('%H:%M:%S'),len(v),'cores',len(opts),'near',flush=True)
   avail=[r for r in opts if (r[1],r[2]) not in seen and not (D/(key(*r[1:])+'.json')).exists()]
   for start in range(0,min(len(avail),7*(14-len(pending))),7):
    g=avail[start:start+7];seen.update((r[1],r[2]) for r in g);pending[g[0][1:]]=ex.submit(batch,g,v)
   time.sleep(16)
if __name__=='__main__':main()
PY
cat > select_rules.py <<'PY'
from pathlib import Path
import json,math,collections,ast,re,time
from sample import read
from pack import R
# Engineering priors, expressed as pseudo-observations for the probability of a wrong finished submission.
# Small sample native families may change substantially as complete trajectories arrive.
PRIOR={'codec':.055,'inv':.14,'opt':.19,'bank':.075,'mathbank':.10,'sql':.18,'fast':.14,'xslt':.22,'compile':.27,'rpc':.26,'manual':.50,'ps':.48,'jq':.42,'sqlvm':.63,'bridge':.63,'synth':.58,'qualification':.58,'diagnose':.57,'releng':.60}
def famprior(f):return PRIOR.get(f,min(.65,PRIOR.get(f[6:],.22)+.12) if f.startswith('field-') else .30)
def duplicates():
 parent={}
 def find(n):
  parent.setdefault(n,n)
  while n!=parent[n]:parent[n]=parent[parent[n]];n=parent[n]
  return n
 for p in (R/'near').glob('*.json'):
  q=read(p)
  if q.get('same'):
   a,b=find(q['a']),find(q['b']);parent[b]=a
 return {k:find(k) for k in parent}
def geth(d,name,h):
 v=read(R/d/(name+'.json'))
 return v if v.get('hash')==h else {}
def qverdict(n,h):
 q=geth('qa',n,h);cf=geth('confirm',n,h);deep=geth('spec2',n,h)
 if deep.get('ok') is False:return False,q,deep
 if q.get('ok') is False:
  if cf.get('ok') is True and cf.get('kind')=='none' and not cf.get('issues'):return True,q,cf
  return False,q,cf
 if deep.get('ok') or q.get('ok'):return True,q,deep
 return None,q,deep
def branchscore(p,f):
 if f=='manual':
  s=(p/'solution/solve.sh').read_text();ins=(p/'instruction.md').read_text();return min(2.5,len(s)/10000+.00007*len(ins))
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
  if valid is False or (v.get('ok') is False):continue
  fam=st['fam'];core=st.get('core',n);samp=results.get((n,h),[]);S=sum(s=='S' for k,s in samp);F=sum(s=='F' for k,s in samp)
  b=read(R/'blind'/n/(h+'.json'));pr=famprior(fam);g=z[fam];cnt=g['S']+g['F']
  # Shrink completed-only family frequency: fast finishers are overrepresented among rolling cohorts.
  eff=min(15,.40*cnt);rate=(6*pr+(eff*g['F']/cnt if cnt else 0))/(6+eff)
  odds=math.log((rate+.012)/(1.012-rate))
  if b.get('state')=='fail':odds+=.72
  if b.get('state')=='pass':odds-=1.10
  nhard=q.get('hard',3)
  if c.get('hard'):nhard=(nhard+c['hard'])/2
  odds+=.20*(nhard-3) + .33*(branchscore(p,fam)-1.4)
  if v.get('wrapper_likely'):odds-=3.9
  odds+=1.60*F-.95*S
  pf=1/(1+math.exp(-odds))
  # Ranking model, not a prediction of a grader outcome; slight bonus to tasks with verified facts.
  value=(1-(1-pf)**4-4*pf*(1-pf)**3)*(.95 if valid is True else (.61 if fam=='manual' else .81))
  value+=.022*(valid is True)+.009*bool(v.get('ok'))+.001*int(h[:4],16)/65536
  if F>=2:value+=.15
  if S>=3:value*=.30
  out.append((value,n,h,p,core,fam,S,F,valid,b.get('state'),pf))
 return sorted(out,reverse=True)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('curate.py');s=p.read_text();a=s.index(' res=stats()');b=s.index(' rows=filtered[:400]');s=s[:a]+''' from select_rules import scores,duplicates
 res=stats();excl=set((R/'exclude.txt').read_text().split()) if (R/'exclude.txt').exists() else set();dups=duplicates()
 rows=scores(res);filtered=[];cores=set()
 for r in rows:
  if r[1] in excl:continue
  core=dups.get(r[4],r[4])
  if core in cores:continue
  cores.add(core);filtered.append(r[:4])
'''+s[b:];p.write_text(s)
PY
python3 -m py_compile near.py select_rules.py curate.py
true
