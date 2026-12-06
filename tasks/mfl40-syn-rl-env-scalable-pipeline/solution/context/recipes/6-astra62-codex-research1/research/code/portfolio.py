"""Compare three fixed-size portfolios drawn from the same valid candidate versions. Descriptive, not an out-of-sample prediction."""
from selection import rank
from live import *
from evidence import ss,write
from confirmpair import union,firm
L=Path('/var/log/rsi/research')
def measure():
 x,_,_=rank();y,_,_=rank(True);pool={r['s']:r for r in x+y};edge=collections.defaultdict(set)
 for v in union():
  if firm(v):edge[v['a']].add(v['b']);edge[v['b']].add(v['a'])
 def origin(s):return (R/'lineages'/s).read_text().strip() if (R/'lineages'/s).exists() else s
 outs=[read(f,{}) for f in (R/'outcomes').glob('*.json')]
 def hashit(v):return hashlib.sha256(('fixed 2026-11 portfolio '+v['s']).encode()).hexdigest()
 def take(vs):
  chosen=[];labels=set();parents=set()
  for q in vs:
   s=q['s'];p=origin(s)
   if edge[s]&labels or p in parents:continue
   chosen.append(q);labels.add(s);parents.add(p)
   if len(chosen)>=220:break
  return chosen
 algs=[('Uniform deterministic hash',take(sorted(pool.values(),key=hashit))),('Specification-accepted first, hash within tier',take(sorted(pool.values(),key=lambda v:(not v['final'],hashit(v))))),('Difficulty combined with exact specification evidence',take(sorted(pool.values(),key=lambda v:(-v['score'],v['s']))))]
 t=f"I also compared three selection rules on the same {len(pool)} mechanically admitted versions. Each picked 220 while excluding confirmed mechanism and lineage overlap. The candidate set is the union of score-ranked and completed-spec-only shortlists. Different hashes of the same project are not multiple observations.\n\n|Selection rule|Selected|Completed local spec evidence|Observed Qwen solves / finished on exact selection|Other endings|\n|---|---:|---:|---:|---:|\n"
 for nm,rr in algs:
  ids={(r['s'],r['dg']) for r in rr};os=[ss.classify(v) for v in outs if (v.get('slug'),v.get('dg')) in ids];t+=f"|{nm}|{len(rr)}|{sum(r['final'] for r in rr)}|{os.count('S')} / {os.count('S')+os.count('F')}|{os.count('U')}|\n"
 t+='\nThis describes coverage and selection tradeoffs. Attempts did not finish uniformly, and the combined rule uses prior agent outcomes, so this is not a blind estimate of grade or of causal improvement. An original quick failure caused by a false task-author directive is excluded even when it would boost a difficulty-only score.\n'
 (L/'PORTFOLIO.md').write_text(t);print(len(pool),[len(x[1]) for x in algs])
if __name__=='__main__':measure()
