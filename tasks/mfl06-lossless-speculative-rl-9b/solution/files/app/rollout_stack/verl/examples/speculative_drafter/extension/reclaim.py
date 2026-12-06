"""Reclaim only completed label caches produced by this build.

The main and rich stages are complete before starting the independent extension.
The original trajectories, local checkpoints, and all boundary features used by
the final fit are retained. Nothing outside the specified build directory is touched.
"""
import sys,shutil
from pathlib import Path
w=Path(sys.argv[1]).resolve()
if not w.is_relative_to(Path('/app/work')) or w==Path('/app/work'):
 raise ValueError('Use a dedicated build directory under /app/work')
for key in ['ckpt/final/model.safetensors','runs/boundary/student.safetensors','boundary/data/trajectories/rep0_b0.json']:
 if not (w/key).is_file():raise FileNotFoundError(w/key)
for name in ('features','latent','full_taps','lookup','neighbors'):
 p=w/name
 if p.exists() and not p.is_symlink():shutil.rmtree(p)
for p in (w/'boundary/data/trajectories').glob('trace[0-7]'):
 if p.is_dir() and not p.is_symlink():shutil.rmtree(p)
