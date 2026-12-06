"""Copy locally built code into empty writable scratch; weights are never involved."""
import json
import shutil
import sys
from pathlib import Path

source, scratch=map(Path,sys.argv[1:])
for sub in ('vllm-cache/deep_gemm/cache','triton-cache'):
    origin=source/sub
    if not origin.is_dir():continue
    dest=scratch/sub
    dest.mkdir(parents=True,exist_ok=True)
    for folder in origin.iterdir():
        if not folder.is_dir() or folder.is_symlink():continue
        new=dest/folder.name
        new.mkdir(exist_ok=True)
        for f in folder.iterdir():
            if not f.is_file() or f.is_symlink():continue
            target=new/f.name
            if f.name.startswith('__grp__') and f.suffix=='.json':
                group=json.loads(f.read_text())
                # Triton stores absolute child paths. Rebuild them in the new cache.
                group['child_paths']={k:str(new.resolve()/Path(v).name) for k,v in group['child_paths'].items()}
                target.write_text(json.dumps(group))
            else:
                shutil.copyfile(f,target)
