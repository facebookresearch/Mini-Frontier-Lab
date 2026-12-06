"""Mix independently sampled verification boundaries; retain disjoint validation IDs."""
import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('work',type=Path);a=p.parse_args();dest=a.work/'mixture'
fields=('features','latent','full_taps','lookup','neighbors','anchors')
for name in fields:(dest/name).mkdir(parents=True,exist_ok=True)
seen=set()
for base in ('extension','boundary'):
 src=a.work/base;used=0
 for f in sorted((src/'features').glob('*.safetensors')):
  rid=int(f.stem)
  if base=='boundary' and rid%3!=1:continue
  if rid in seen:raise ValueError(f'Duplicate prompt {rid}')
  seen.add(rid);used+=1
  for name in fields:
   q=src/name/f.name;link=dest/name/f.name
   if not q.is_file():raise FileNotFoundError(q)
   if link.is_symlink():
    if link.resolve()!=q.resolve():raise ValueError(link)
   else:link.symlink_to(q.resolve())
 print('trajectory source',base,used,flush=True)
