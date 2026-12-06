"""The request/position joins supersede the large collection buffers."""
from pathlib import Path
import sys,shutil
w=Path(sys.argv[1]).resolve()
if w.name!='extension' or not w.is_relative_to(Path('/app/work')):raise ValueError(w)
if len(list((w/'anchors').glob('*.safetensors')))<1000:raise RuntimeError('missing joined branch labels')
for f in (w/'data/trajectories').glob('trace[0-7]'):
 if f.is_dir() and not f.is_symlink():shutil.rmtree(f)
