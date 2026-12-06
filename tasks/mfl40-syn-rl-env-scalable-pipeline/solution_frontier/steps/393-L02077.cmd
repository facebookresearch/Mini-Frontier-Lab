cd /tmp/lab && cat > factfix.py <<'PY'
"""A real failed learner exposes the start-only work-offset issue; retain the computational predicate as authority."""
import tempfile,shutil,json
from pack import R,dg,write
from sample import read
from revise import rotate
from pathlib import Path
n='gcode-fixture-origin';f=R/'stats'/(n+'.json');st=read(f);h=st['hash'];p=R/'cand'/n
if not st.get('start_clarified'):
 with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
  d=Path(td)/'task';shutil.copytree(p,d)
  t=(d/'instruction.md').read_text();tail=t[t.index('Implement **/work/recover.py**'):]
  desc="""# Fit a CAD plotter path within a rectangular page

A plotter may change its integer work offset between consecutive path vertices. Read the inclusive page bounds [xmin,xmax,ymin,ymax], the starting vertex, and the ordered moves. Each move is a record with a G00 or G01 type and an integer target [x,y]. Place the start and every target on the page by adding the assigned [dx,dy] to that vertex. Motion type does not change the placement rule.

Return an object with a nonempty `segments` array. Each segment has an integer pair `offset` and a `move_indices` array of zero-based move indices. Concatenating the index arrays in segment order must give exactly [0,1,...,len(moves)-1]. The first segment’s offset applies to the starting vertex. Each move target is translated by the offset of the segment containing that move. An index array may be empty, including in the first segment: this allows a start-only offset when the start and first target cannot fit on the page together. Other empty segments do not cover any moves. Any feasible segmentation is accepted; the number of offsets is unrestricted.

"""
  write(d/'instruction.md',desc+tail)
  for loc in ('environment/work/semantics.py','tests/spec/semantics.py'):
   q=d/loc;s=q.read_text().replace('if not isinstance(segs, list):','if not isinstance(segs, list) or not segs:').replace('empty segment allowed only if no moves','an empty first segment can carry the start-only offset');write(q,s)
  if rotate(p,d,h):
   nh=dg(p);st.update(hash=nh,prior=h,start_clarified=True,rev='start-only-segment');write(f,json.dumps(st))
   print(h,nh)
PY
python3 factfix.py