"""Record the actual build's source, config and frozen checkpoint hashes."""
import hashlib
from pathlib import Path

def main():
    src=Path(__file__).resolve().parent
    stack=src.parents[2]
    model=stack/'verl/verl/models/qwen35_mtp'
    manifest=src/'SHA256SUMS'
    files={stack/'rollout.json',model/'config.json',model/'model.safetensors'}
    for root in (src,stack/'engine_overlays'):
        files.update(f for f in root.rglob('*') if f.is_file() and f.suffix in ('.py','.cc','.sh'))
    lines=[]
    for f in sorted(files):
        if f.is_symlink():raise ValueError(f'external link in deployment: {f}')
        with f.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        lines.append(f'{digest}  {f.relative_to(stack)}\n')
    manifest.write_text(''.join(lines))

if __name__=='__main__':main()
