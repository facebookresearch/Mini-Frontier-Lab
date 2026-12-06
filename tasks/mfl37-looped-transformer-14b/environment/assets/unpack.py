#!/usr/bin/env python3
"""Join verified data parts and install their exact files; no network access."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

LIMIT = 19_000_000

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    h=hashlib.sha256();size=0
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20), b''):
            h.update(b);size+=len(b)
    return size,h.hexdigest()

def checked_path(name):
    p=PurePosixPath(name)
    require(isinstance(name,str) and str(p)==name and not p.is_absolute()
            and name not in ('','.','..') and '..' not in p.parts, 'Unsafe member path')
    return p

def read_manifest(path, expected_sha=None):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<1<<20, 'Invalid asset manifest')
    raw=path.read_bytes()
    if expected_sha:
        require(hashlib.sha256(raw).hexdigest()==expected_sha, 'Asset manifest SHA256 differs')
    m=json.loads(raw)
    require(m.get('schema')=='looped-qwen/offline-data-parts/v1' and m.get('format')=='tar+gzip', 'Unknown data format')
    require(m.get('part_size_max_bytes')==LIMIT and m.get('destination')=='/opt/data', 'Unexpected data contract')
    require(isinstance(m.get('files'),dict) and m['files'], 'Missing file inventory')
    for name,row in m['files'].items():
        p=checked_path(name)
        require(p.parts[0] in ('pool','dev') and type(row['bytes']) is int and row['bytes']>=0, 'Invalid data member')
        require(len(row['sha256'])==64 and all(c in '0123456789abcdef' for c in row['sha256']), 'Invalid file hash')
    require(sum(r['bytes'] for r in m['files'].values())==m['total_uncompressed_bytes'], 'Total file size differs')
    seen=set()
    for i,row in enumerate(m['parts']):
        require(row['path']==f'pool-dev.tar.gz.part-{i:04d}' and row['path'] not in seen, 'Parts must be contiguous and ordered')
        require(type(row['bytes']) is int and 0<row['bytes']<=LIMIT, 'Part exceeds fixed size bound')
        seen.add(row['path'])
    require(seen and sum(p['bytes'] for p in m['parts'])==m['archive']['bytes'], 'Archive size differs')
    return m

def verify_tree(root,m):
    root=Path(root)
    require(root.is_dir() and not root.is_symlink(),'Missing data directory')
    actual={}
    for path in root.rglob('*'):
        require(not path.is_symlink(),'Data directory contains a symlink')
        if path.is_file():actual[path.relative_to(root).as_posix()]=path
    require(set(actual)==set(m['files']), 'Extracted file inventory differs')
    for name,path in actual.items():
        size,sha=digest(path);row=m['files'][name]
        require(size==row['bytes'] and sha==row['sha256'],'Extracted bytes differ: '+name)
    return {'verified':True,'files':len(actual),'bytes':m['total_uncompressed_bytes']}

def install(parts_dir, dest, manifest):
    parts_dir=Path(parts_dir);dest=Path(dest)
    require(not dest.exists() or (dest.is_dir() and not dest.is_symlink() and not any(dest.iterdir())),
            'Destination must be absent or empty')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.data-install-',dir=dest.parent) as temp:
        temp=Path(temp);archive=temp/'archive.tar.gz';staged=temp/'data';staged.mkdir()
        total=hashlib.sha256();archive_bytes=0
        with archive.open('xb') as target:
            for row in manifest['parts']:
                source=parts_dir/row['path']
                require(source.is_file() and not source.is_symlink(),'Missing part: '+row['path'])
                require(source.stat().st_size==row['bytes'],'Part size differs: '+row['path'])
                part=hashlib.sha256();size=0
                with source.open('rb') as f:
                    for b in iter(lambda:f.read(8<<20),b''):
                        part.update(b);total.update(b);size+=len(b);archive_bytes+=len(b);target.write(b)
                require(size==row['bytes'] and part.hexdigest()==row['sha256'],'Part hash differs: '+row['path'])
        require(archive_bytes==manifest['archive']['bytes'] and total.hexdigest()==manifest['archive']['sha256'],
                'Joined archive hash differs')
        seen=set()
        with tarfile.open(archive,mode='r|gz') as tar:
            for member in tar:
                rel=checked_path(member.name)
                require(member.isfile() and member.name in manifest['files'] and member.name not in seen,
                        'Unexpected, duplicate or non-regular archive member')
                row=manifest['files'][member.name]
                require(member.size==row['bytes'],'Archive member size differs')
                target=staged/str(rel);target.parent.mkdir(parents=True,exist_ok=True)
                h=hashlib.sha256();size=0
                stream=tar.extractfile(member);require(stream is not None,'Unreadable member')
                with stream, target.open('xb') as f:
                    for b in iter(lambda:stream.read(8<<20),b''):
                        size+=len(b);require(size<=row['bytes'],'Member exceeds declared size');h.update(b);f.write(b)
                require(size==row['bytes'] and h.hexdigest()==row['sha256'],'Member hash differs')
                os.chmod(target,0o444);seen.add(member.name)
        require(seen==set(manifest['files']),'Archive omitted data members')
        checked=verify_tree(staged,manifest)
        if dest.exists():dest.rmdir()
        os.rename(staged,dest)
        require(verify_tree(dest,manifest)==checked,'Installed data readback differs')
        return checked

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('ASSET_MANIFEST.json'))
    p.add_argument('--manifest-sha256')
    p.add_argument('--parts-dir',type=Path,default=Path(__file__).parent)
    p.add_argument('--dest',type=Path,default=Path('/opt/data'))
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args();m=read_manifest(args.manifest,args.manifest_sha256)
    result=verify_tree(args.dest,m) if args.verify_only else install(args.parts_dir,args.dest,m)
    print(json.dumps(result,sort_keys=True))

if __name__=='__main__':main()
