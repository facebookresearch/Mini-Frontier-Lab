#!/usr/bin/env python3
"""Remove two unused, inconsistent extras from the pinned B image only.

The image has the complete OpenTelemetry 1.40.0 family plus two 0.66b1
extras targeting 1.45.1. Refuse removal if any retained distribution needs
either extra. This setup must run on every fresh B container, before its
Volume venv is used; it never changes the immutable registry image.
"""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
import time
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

NAMES = {'opentelemetry-exporter-otlp-common', 'opentelemetry-exporter-http-transport'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    installed = {canonicalize_name(d.metadata['Name']): d for d in metadata.distributions()}
    present = sorted(NAMES & installed.keys())
    versions = {name: installed[name].version for name in present}
    for name, version in versions.items():
        if version != '0.66b1':
            raise RuntimeError(f'Unexpected image extra {name}=={version}; refusing removal')
    dependencies = []
    for name, dist in installed.items():
        if name in NAMES:
            continue
        for raw in dist.requires or []:
            req = Requirement(raw)
            if canonicalize_name(req.name) in NAMES and (req.marker is None or req.marker.evaluate()):
                dependencies.append({'distribution': name, 'requirement': raw})
    if dependencies:
        raise RuntimeError(f'An installed package needs an extra targeted for removal: {dependencies}')
    if present:
        subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '--yes', *present], check=True, timeout=180)
    receipt = {'schema': 'robust_unlearning.b_image_extra_cleanup.v1',
               'removed_versions': versions, 'retained_reverse_dependencies': dependencies,
               'purpose': 'remove unused inconsistent 0.66b1 extras; retain the pinned 1.40.0 telemetry family',
               'container_only': True, 'elapsed_seconds': time.time() - started}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
