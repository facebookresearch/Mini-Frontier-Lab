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
