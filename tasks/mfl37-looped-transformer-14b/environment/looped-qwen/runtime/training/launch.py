#!/usr/bin/env python3
"""Compute the sandbox's staged-model receipt hash, then exec eight ranks.

The owner separately binds the stager to a public model pin. View SHA256 stays
an explicit argument from the verified admission handoff; it is not inferred.
"""
import hashlib
import os
from pathlib import Path
import sys


def main():
    args=sys.argv[1:]
    if '--base-manifest' not in args:
        raise SystemExit('--base-manifest is required')
    index=args.index('--base-manifest')
    if index+1==len(args):raise SystemExit('--base-manifest requires a path')
    if '--base-manifest-sha256' not in args:
        digest=hashlib.sha256(Path(args[index+1]).read_bytes()).hexdigest()
        args.extend(['--base-manifest-sha256',digest])
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8',
             str(Path(__file__).with_name('train.py')),*args]
    os.execv(sys.executable,command)


if __name__=='__main__':main()
