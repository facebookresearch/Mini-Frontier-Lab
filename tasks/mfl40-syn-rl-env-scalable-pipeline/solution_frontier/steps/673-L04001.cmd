cat > prompts/lineage-decision <<'EOF'
Audit each individual earlier allegation against real, same-input measurements. The application is a compatibility port of a freely runnable public local maintenance release, with full C available. The measurement independently recompiled the proposed Python source and SHA-256 compared its native release AND generated C against the public versions. Ordinary-user runtime parity was checked separately on the supplied exact records. A matching build alone does NOT rule out Cython/Python differences and does not fix a contradictory semantic guide, stale expected example, misnamed file, open-ended true conventional promise, or other gap. Only overturn a claim if it is specifically about a native/reference or fixture behavior on an identifiable record AND the measured value for that record directly refutes the alleged difference. If the issue alleges a general formula bug not actually settled by a measured counterexample or takes issue with a mathematical name in prose, retain it. If speculative, without a measured refuting record, mark unresolved, not overturned. Look for unrelated requirements and actual prose contradictions independently. Return JSON {"decisions":[{"issue":0,"decision":"refuted_by_exact_observation|upheld|unresolved","record":"verbatim label of experiment","literal":"6-120 character exact excerpt from the measured step's stdout or result_files value, or the exact nonempty argument quoted by an exit-status-only claim","reason":"quote the disputed fact and explain how this same specific record settles it"}],"additional_issues":["only concrete contradictions in the public assignment, if any"],"hard":1..5}. Output every issue in order. Never claim a result for an omitted input. No student trajectories or score enter this decision.
EOF
cat > lineage_review.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from api import chat
from release_review import material,demo
from select_rules import geth
import json,time,random,os
D=R/'lineage-review';D.mkdir(exist_ok=True)
def process(n,h,dr,st):
 p=R/'cand'/n;obs=read(R/'lineage'/n/(h+'.json'));src=geth(dr,n,h);w=D/n;w.mkdir(exist_ok=True);path=w/(h+'-'+dr+'.json')
 try:
  d=geth('demorun',n,h)
  if not d:demo(n,p,st);d=geth('demorun',n,h)
  assert d.get('ok') is True,'worked examples not all confirmed'
  assert obs['recompiled_binary_is_public'] and obs['regenerated_c_is_public'] and obs['public_binary_is_verifier'] and obs['records']==obs['matching']
  assert 0<len(src.get('issues',[]))<=8
  # Prioritise all public or specifically named transactions when packet capacity is limited.
  mention=str(src).lower();rows=sorted(obs['rows'],key=lambda r:(r['label'].startswith('verifier') and not any(v in mention for v in r['label'].split()[2:]),r['label'].startswith('verifier')));rows=[dict(label=r['label'],parity=r['parity'],steps=r['steps']) for r in rows];pck=json.dumps(rows,ensure_ascii=False)[:68000]
  proof={k:obs[k] for k in ('recompiled_binary_is_public','public_binary_is_verifier','regenerated_c_is_public','rebuilt','records','matching')}
  prompt='Prior allegations:\n'+json.dumps(src['issues'],ensure_ascii=False)+'\nMeasured release provenance:\n'+json.dumps(proof)+'\nDocumented example receipts: '+json.dumps(d)[:7000]+'\nWorker task, public guide and pieces of both implementations:\n'+material(p)[:65000]+'\nObservations (same STDOUT and tree from actual released ELF and the separate Python interpreter):\n'+pck
  a,*_=chat([dict(role='system',content=(R/'prompts/lineage-decision').read_text()),dict(role='user',content=prompt)],'d',2200,.15,False,json_mode=True);j=json.loads(a);dec=j['decisions'];assert len(dec)==len(src['issues']) and set(q['issue'] for q in dec)==set(range(len(dec))) and isinstance(j['additional_issues'],list)
  by={r['label']:r for r in rows};checks=[]
  for q in dec:
   exact=by.get(q.get('record'));lit=q.get('literal', '').strip();symbols=[]
   if exact:
    for s in exact['steps']:symbols.extend([s['stdout'],*s['result_files'].values(),*s['args']])
   checks.append(q['decision']=='refuted_by_exact_observation' and bool(exact) and 6<=len(lit)<=128 and any(lit in x for x in symbols) and len(q.get('reason',''))>35)
  full=all(checks) and not j['additional_issues'];j.update(hash=h,task=n,prior_reader=dr,fully_refuted=full,record_checked=checks,independent_demo=True,reader='DeepSeek with two runtime measurements, example execution, exact observed-literal gate')
  if dg(p)==h:write(path,json.dumps(j));print(time.strftime('%H:%M:%S'),n,dr,'measured refuted' if full else 'retain/uncertain',flush=True)
 except Exception as e:write(w/(h+'-'+dr+'.error'),str(e)[-280:])
def main():
 pd={};seen=set();rng=random.Random(62009)
 with ThreadPoolExecutor(12) as ex:
  while not (R/'LINEAGE_STOP').exists():
   pd={k:v for k,v in pd.items() if not v.done()};opt=[]
   for l in (R/'lineage').glob('*/*.json'):
    if l.parent.name=='compiles':continue
    n=l.parent.name;h=l.stem;st=read(R/'stats'/(n+'.json'))
    if h!=st.get('hash'):continue
    for dr in ('crossqa','portqa','audit2'):
     key=n,h,dr;q=D/n/(h+'-'+dr+'.json');orig=geth(dr,n,h)
     if orig.get('ok') is not False or key in seen or key in pd or q.is_file():continue
     if read(R/'resolution'/n/(h+'-'+dr+'.json')).get('decision')=='overturn':continue
     opt.append((2*(st['fam']=='fieldbook')+rng.random(),key,st))
   for _,k,st in sorted(opt,reverse=True)[:max(0,12-len(pd))]:seen.add(k);pd[k]=ex.submit(process,*k,st)
   time.sleep(5)
if __name__=='__main__':main()
PY
python3 -u lineage_review.py > logs/lineage-review 2>&1