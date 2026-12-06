"""Normalize actual operations before nearest-neighbor screening: domain labels alone miss isomorphic assignments."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import ast,hashlib,json,time,random,re,math,itertools
from pack import R,write
from sample import read
from near import sim_pairs,toks,key
from api import chat
D=R/'mechanisms';N=R/'near2';D.mkdir(exist_ok=True);N.mkdir(exist_ok=True)
def source(p,s):
 f=s.get('fam');cd=p/'environment/work';sol=p/'solution'
 if f in ('repo','archive'):return (sol/'portable.py').read_text()
 if f=='manual':return (sol/'solve.sh').read_text().split("<<'RSI_PROGRAM_EOF'\n",1)[-1].split('\nRSI_PROGRAM_EOF',1)[0]
 if f in ('scan','synth','campaign'):
  if (cd/'readback.c').is_file() and not (sol/'equations.py').is_file():return (cd/'readback.c').read_text().split('word measurement(',1)[-1]
  for q in ('equations.py','plan.py'):
   if (sol/q).is_file():return (sol/q).read_text()
 files=[cd/x for x in ('semantics.py','runtime.py','legacy.py','device.py','service.py')]
 return '\n'.join(p.read_text() for p in files if p.is_file()) or (sol/'solve.sh').read_text()
def pick():
 cores={}
 for p in (R/'stats').glob('*.json'):
  n=p.stem;st=read(p);f=st.get('fam','');c=st.get('core',n);d=R/'cand'/n
  if not d.is_dir() or not st.get('hash'):continue
  output=(Path('/app/output/tasks')/n).is_dir();score=10*output+2*(f in ('archive','repo','manual','campaign','stress','scan','sqlvm'))+1.2*bool(st.get('archive_docs'))+.35*bool(st.get('extended'))
  if c not in cores or score>cores[c][0]:cores[c]=(score,n,d,st)
 return cores
def feat(src):
 try:root=ast.parse(src)
 except:return []
 word=[]
 for n in ast.walk(root):
  if isinstance(n,(ast.operator,ast.cmpop,ast.boolop,ast.unaryop,ast.For,ast.While,ast.If,ast.Try,ast.IfExp,ast.ListComp,ast.DictComp,ast.Slice,ast.Yield,ast.With,ast.Match)):word.append(type(n).__name__)
  if isinstance(n,ast.Call):
   if isinstance(n.func,ast.Attribute):word.append('call-'+n.func.attr)
   elif isinstance(n.func,ast.Name) and n.func.id in ('abs','round','ord','chr','int','float','len','min','max','sorted','range','set','enumerate','zip','map','divmod','sum','reversed'):word.append('call-'+n.func.id)
 return word
def request(group):
 msg='For each original engineering candidate independently extract its actual computational mechanism from the source and ticket. Strip domain imagery, template phrasing, vocabulary unique only to the product and file names. Preserve the concrete input structure, decisive algorithm, mathematical constraints, significant protocol/transaction semantics, required computations and target execution restriction when substantive. Identify when two supposedly different tasks would admit the same implementation just by renaming fields/parameters. Do not use generic labels like "parse transform output". Return JSON {"cards":[{"id":1,"operation":"35-70 words of specific neutral algorithmic description","keywords":"8-15 canonical technical phrases separated by spaces","distinctive":"one indispensable unusual operation"}]}. One card per supplied numbered source.'
 parts=[]
 for i,(v,n,p,st,c,h,src) in enumerate(group,1):
  intro=(p/'instruction.md').read_text()[:2600];bits=src if len(src)<20000 else src[:11500]+'\n[code excerpt]\n'+src[-6500:]
  parts.append(f'{i}. {n}\n{intro}\nActual core computation:\n{bits}')
 try:
  s,*_=chat([dict(role='system',content=msg),dict(role='user',content='\n\n'.join(parts))],'d',2000,.14,False,json_mode=True);r=json.loads(s)['cards']
  for x in r:
   i=x['id']-1;v,n,p,st,c,h,src=group[i];assert len(x['operation'])>55;x.update(core=c,n=n,source=h,fam=st['fam']);write(D/(h+'.json'),json.dumps(x))
 except Exception as e:print('card fail',str(e)[:120],flush=True)
def compare(group,cards):
 prompt='Decide for each pair separately whether it is the SAME CORE technical work with a domain change, filename/interface substitution or slight parameter changes. The same runtime porting target, broad algorithmic area, data type or one shared primitive alone does not make two substantial different computations duplicates. Conversely, different industrial stories around the same linear elimination, graph traversal, causal update rules or normalized core do not make two tasks independent. Compare actual neutral operation, representation and domain-specific stages. Output json {"pairs":[{"id":1,"same":true|false,"reason":"specific critical commonality or difference"}]}.'
 data=[]
 for i,(cs,a,b) in enumerate(group,1):
  x=cards[a];y=cards[b];data.append(f'{i}. A: {x["n"]} {x["operation"]} {x["distinctive"]}\nB: {y["n"]} {y["operation"]} {y["distinctive"]}')
 try:
  s,*_=chat([dict(role='system',content=prompt),dict(role='user',content='\n\n'.join(data))],'d',2200,.12,False,json_mode=True);r=json.loads(s)['pairs']
  for x in r:
   cs,a,b=group[x['id']-1];assert type(x['same']) is bool;write(N/(key(a,b)+'.json'),json.dumps(dict(a=a,b=b,same=x['same'],why=x['reason'],similarity=round(cs,3),mode='domain-neutral actual mechanism')))
 except Exception as e:print('pair fail',str(e)[:120],flush=True)
def main():
 seen=set();seenpair=set();pend={};jobs={};rng=random.Random(2635);last=0;neighbors=[]
 with ThreadPoolExecutor(18) as ax,ThreadPoolExecutor(12) as bx:
  while not (R/'MECHANISM_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};jobs={k:f for k,f in jobs.items() if not f.done()};cores=pick();options=[];cards={}
   for c,(v,n,p,st) in cores.items():
    try:src=source(p,st)
    except:continue
    h=hashlib.sha256((c+'\0'+src).encode()).hexdigest();file=D/(h+'.json')
    if file.is_file():cards[c]=read(file)
    elif h not in seen:options.append((v+rng.random(),n,p,st,c,h,src))
   options.sort(reverse=True)
   for j in range(0,min(len(options),3*(18-len(pend))),3):
    g=options[j:j+3];seen.update(x[5] for x in g);pend[g[0][5]]=ax.submit(request,g)
   if time.time()-last>30:
    vv={c:(x['operation']+' '+x.get('keywords',''),x['distinctive']) for c,x in cards.items() if x.get('operation') and x.get('distinctive')};neighbors=sim_pairs(vv) if vv else [];last=time.time()
    print(time.strftime('%H:%M:%S'),len(cores),'cores',len(vv),'neutral cards',len(neighbors),'neighbors',flush=True)
   opts=[z for z in neighbors if z[1] in cards and z[2] in cards and (z[1],z[2]) not in seenpair and not (N/(key(z[1],z[2])+'.json')).exists()]
   for j in range(0,min(len(opts),8*(12-len(jobs))),8):
    group=opts[j:j+8];seenpair.update((a,b) for cs,a,b in group);jobs[group[0][1:]]=bx.submit(compare,group,cards.copy())
   time.sleep(8)
if __name__=='__main__':main()
