cat > diagnostic_contracts.py <<'PY'
"""Find compared diagnostic strings, pair them to a real AST formatting site and inspect the actual worker contract."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import re,ast,json,time,random,tempfile,shutil
from pack import R,write,dg
from sample import read
from select_rules import geth,qverdict
from manual_review import proc
from api import chat
from revise import rotate
D=R/'diagnostic-crosswalk';D.mkdir(exist_ok=True)
DIAG=re.compile(r'(?i)error|warning|diagnostic|message|reason|violation|failure')
def walk(x,path=()):
 if isinstance(x,list):
  for i,v in enumerate(x):yield from walk(v,path+(i,))
 elif isinstance(x,dict):
  for k,v in x.items():yield from walk(v,path+(k,))
 elif isinstance(x,str) and 5<=len(x)<370 and any(isinstance(k,str) and DIAG.search(k) for k in path):yield path,x
def inspect(n,st):
 p=R/'cand'/n;h=st['hash'];w=D/n/h;w.mkdir(parents=True,exist_ok=True)
 try:
  sh=(p/'solution/solve.sh').read_text();src=sh.split("<<'RSI_PROGRAM_EOF'\n",1)[1].split('\nRSI_PROGRAM_EOF',1)[0];tree=ast.parse(src);lines=src.splitlines();t=(p/'instruction.md').read_text();docs='\n'.join(z.read_text() for z in (p/'environment/work').rglob('*.md'));cards=proc(p);forms=[];par={ch:node for node in ast.walk(tree) for ch in ast.iter_child_nodes(node)}
  for node in ast.walk(tree):
   if isinstance(node,ast.JoinedStr):
    seg=[x.value if isinstance(x,ast.Constant) else None for x in node.values]
   elif isinstance(node,ast.Constant) and isinstance(node.value,str) and not isinstance(par.get(node),ast.JoinedStr):seg=[node.value]
   else:continue
   if sum(len(x) for x in seg if x)>190 or not any(x and len(x.strip())>=4 for x in seg):continue
   rule=re.compile('^'+''.join(re.escape(x) if x is not None else '.+?' for x in seg)+'$',re.S);cur=node;parents=[]
   while cur in par and not isinstance(cur,ast.FunctionDef):
    cur=par[cur];parents.append(cur)
   if not isinstance(cur,ast.FunctionDef):continue
   li=node.lineno;pp=[l for l in parents if isinstance(l,ast.If)];causes=[ast.unparse(u.test)[:260] for u in pp[:3]];entry=dict(template=ast.unparse(node),owner=cur.name,guard_context=causes,line=lines[li-1].strip(),nearby='\n'.join(lines[max(0,li-7):li+2]));forms.append((rule,seg,entry))
  observations=[];seen=set()
  for c in cards:
   for ix,s in enumerate(c.get('steps',[])):
    for field,x in walk(s.get('corresponding_captured_observations',{})):
     for pattern,seg,entry in forms:
      if not pattern.fullmatch(x):continue
      fixed=[z.strip() for z in seg if z and len(z.strip())>=4];key=(str(field[0]),entry['template'])
      if key in seen:continue
      seen.add(key);observations.append(dict(case=c.get('name'),step=ix,key_path=list(field),observed=x,format=entry,exact_in_ticket=x.lower() in t.lower(),all_fragments_in_ticket=all(z.lower() in t.lower() for z in fixed),all_fragments_in_public=all(z.lower() in (docs+t).lower() for z in fixed)))
  if dg(p)!=h:return
  write(w/'matches.json',json.dumps(dict(hash=h,templates=observations,examined_cases=len(cards))))
  risks=[x for x in observations if not x['all_fragments_in_public']];
  if not risks:return
  sys='''Audit only exact machine diagnostics that the verifier actually compares. You get real joined case outputs, their exact literal/formatted reference sites, nearby code, the original engineering assignment and worked docs. Some flagged substrings are false positives: the contract may already give a generic template/symbol or named standard. Is a worker required to guess exact nonstandard text, conditional rule or order? If yes, produce a concise worker-facing Markdown contract (including what fires each diagnostic, exact spelling, dynamic fields and ordering if applicable). The amendment must be true of the entire documented supported scope and must not name private cases or reveal a solution. If the only discrepancy is a genuine incorrect reference, or you cannot specify it precisely, do not patch. JSON {"verdict":"specified|needs_documentation|unresolved","reason":"evidence","clauses":[{"source_template":"exact template string from the evidence","documentation":"completed project-specific prose with exact formatting and trigger"}]}. Only propose additions grounded in the actual public task and complete real source. No unmentioned speculative clauses.'''
  jdat='Evidence:\n'+json.dumps(risks,ensure_ascii=False)[:21000]+'\nWhole worker ticket:\n'+t+'\nWorked docs:\n'+docs[:13500]+'\nComplete source:\n'+src[:58000];a,*_=chat([dict(role='system',content=sys),dict(role='user',content=jdat)],'d',2600,.17,False,json_mode=True);j=json.loads(a);write(w/'review.json',json.dumps(j));
  if j.get('verdict')!='needs_documentation':return
  clauses=j.get('clauses',[]);assert 0<len(clauses)<=16 and all(isinstance(x['documentation'],str) and 25<len(x['documentation'])<1700 and any(x['source_template']==r['format']['template'] for r in risks) for x in clauses)
  upd='\n\nDiagnostic records use these exact conventions:\n\n'+'\n'.join('- '+x['documentation'].strip() for x in clauses)+'\n';checkmsg='Independently verify the proposed additional diagnostic clauses against every source site and the original contract shown, including order, dynamic placeholders, triggering/negation, and every actually compared literal. Return JSON {"ok":true/false,"why":"precise confirmation or counterexample"}. Approve only if every clause is truthful everywhere it purports to hold and every observed unmentioned diagnostic is explained; no guessed prose. Do not require any unrelated changes.'
  b,*_=chat([dict(role='system',content=checkmsg),dict(role='user',content=jdat+'\nProposed public addition:\n'+upd)],'d',1100,.12,False,json_mode=True);v=json.loads(b);write(w/'confirmed.json',json.dumps(v))
  if v.get('ok') is not True or dg(p)!=h or st.get('diagnostic_crosswalk'):return
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   d=Path(td)/'stage';shutil.copytree(p,d);write(d/'instruction.md',t.rstrip()+upd)
   if dg(p)!=h or not rotate(p,d,h):return
  nh=dg(p);st.update(hash=nh,prior=h,diagnostic_crosswalk=len(clauses));write(R/'stats'/(n+'.json'),json.dumps(st));write(w/'applied',nh);print(time.strftime('%H:%M:%S'),'public diagnostic formats',n,len(clauses),flush=True)
 except Exception as e:write(w/'error',str(e)[-260:])
def main():
 rows=[];rng=random.Random(222)
 for z in (R/'stats').glob('*.json'):
  n=z.stem;st=read(z);h=st.get('hash');
  if st.get('fam')=='manual' and h and geth('adm',n,h).get('ok') and qverdict(n,h)[0] is not False:rows.append((rng.random()+2*(Path('/app/output/tasks')/n).is_dir(),n,st))
 with ThreadPoolExecutor(13) as ex:list(ex.map(lambda z:inspect(z[1],z[2]),sorted(rows,reverse=True)))
if __name__=='__main__':main()
PY
python3 -u diagnostic_contracts.py > logs/diag-contracts 2>&1