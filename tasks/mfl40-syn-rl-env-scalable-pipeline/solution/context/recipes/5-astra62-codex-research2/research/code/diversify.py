"""Prefer a varied commissioning workload when substantially the same inverse pipeline transfers intact across devices."""
import math,re,hashlib
from collections import Counter
def signature(p,fam):
 f=p/'environment/work/readback.c'
 if not f.is_file():return 'other'
 c=f.read_text().split('word measurement(',1)[-1]
 # Describe substantive computational structure independent of parameter and setting names.
 bits=[]
 for name,pat in [('recurrence',r'for\s*\('),('piecewise',r'\?|\bif\s*\('),('product',r'\btimes\('),('wrapped',r'\bfrem\('),('shift',r'\b(?:lshiftw|rshiftw)\('),('quantized',r'\bfdivi\('),('lookup',r'slot\([^\n;]{0,42}slot\('),('clipped',r'\b(?:larger|smaller|magnitude)\(')]:
  c2=len(re.findall(pat,c));bits.append(2 if c2>4 else int(c2>0))
 return tuple(bits)
def choose(rows,limit,dups=None,device_cap=40):
 dups=dups or {};used=set();core=lambda r:dups.get(r[4],r[4])
 left=list(rows);selected=[];count=0;by=Counter();avail=[];others=[]
 for r in left:
  if r[5] in ('scan','synth','coupled'):
   tag=signature(r[3],r[5]);avail.append((r,tag))
  else:others.append(r)
 i=0
 while len(selected)<limit and (i<len(others) or avail):
  while i<len(others) and core(others[i]) in used:i+=1
  avail=[a for a in avail if core(a[0]) not in used] if count<device_cap else []
  if i==len(others) and not avail:break
  def value(q):
   r,t=q;return r[0]-(.0075*max(0,count-13)+.032*by[t])
  ix=max(range(len(avail)),key=lambda z:value(avail[z])) if avail else None
  if i<len(others) and (ix is None or others[i][0]>=value(avail[ix])):
   selected.append(others[i]);used.add(core(others[i]));i+=1
  else:
   r,t=avail.pop(ix);count+=1;by[t]+=1;selected.append(r);used.add(core(r))
 return selected
