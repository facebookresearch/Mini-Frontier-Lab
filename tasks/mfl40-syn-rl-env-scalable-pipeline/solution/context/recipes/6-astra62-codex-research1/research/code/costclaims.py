"""Exclude only versions whose text actually retains one of the reproduced cost-definition conflicts."""
from live import *
routes=('admitted','finalpool','uppool','typedpool','derivepool','sealpool','editpool','semready','fproofpool','cardpool','plaincardpool','docpool')
def test(s,p):
 t=(p/'instruction.md').read_text();pub=(p/'environment/work/model.py').read_text();sh=(p/'solution/solve.sh').read_text()
 if s=='phi-move-parallel-copy-scheduling':
  nums=read(p/'environment/work/example-result.json',[]);mins=min((min(z[:2]) for q in nums for z in q),default=0)
  if mins<0 and 'All costs are non-negative integers' in t+'\n'+pub+'\n'+sh:return 'The worked result has a cost coordinate of '+str(mins)+' but the task text or installed private and public documentation states that all costs are nonnegative.'
 elif s=='xdr-record-marking-fragment-stream':
  if 'fragment_count_penalty is (num_fragments-2)*100' in t and 'variance' not in t.lower() and 'int(variance * 10)' in pub:return 'The declared second cost lists the fragment-count charge but omits the additional int(10 * variance) contribution in the public scorer.'
 elif s=='prune-autotools-libtool-la-deps':
  if 'costA = number of surviving transitive dependencies' in t and 'transitive closure' in t:return 'The private and public scorer charge a unit for each explicit retained edge occurrence; they do not compute transitive closure. Only enumerated 3/4 cycles are forbidden, not general acyclicity.'
if __name__=='__main__':
 for s in ('phi-move-parallel-copy-scheduling','xdr-record-marking-fragment-stream','prune-autotools-libtool-la-deps'):
  for d in routes:
   p=R/d/s
   if not p.exists():continue
   e=test(s,p)
   if e:
    dg=digest(p);v=R/'critique-rulings'/s;v.mkdir(exist_ok=True);js(v/(dg+'.json'),dict(status='DROP',source='desk-confirmed',dg=dg,method=method(s),evidence=e))
