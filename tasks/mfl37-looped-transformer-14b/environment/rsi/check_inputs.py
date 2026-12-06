"""Read-only offline checks of the provided GPUs, model and public data."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import time


def member(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or str(rel) != name:
        raise ValueError('Invalid pinned relative path')
    path = Path(root) / name
    if not path.is_file() or path.is_symlink():
        raise ValueError('Missing pinned regular file: ' + name)
    return path


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def verify_files(root, files):
    total = 0
    for name, row in files.items():
        path = member(root, name)
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Pinned size or SHA256 differs: ' + name)
        total += row['bytes']
    return {'files': len(files), 'bytes': total, 'verified': True}


def verify_gpu(output):
    rows = [line.rsplit(',', 1) for line in output.strip().splitlines()]
    if len(rows) != 8:
        raise ValueError('Exactly eight H100 GPUs are required')
    for row in rows:
        if len(row) != 2 or 'H100' not in row[0] or int(row[1].strip()) < 76800:
            raise ValueError('Every GPU must be an H100 with 80 GB nominal memory')
    return {'count': 8, 'gpu': 'H100', 'verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-pin', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--asset-manifest', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--gpu-check', action='store_true')
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    record = {'started_epoch': time.time(), 'passed': False, 'network_used': False}
    try:
        if args.gpu_check:
            process = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total',
                                      '--format=csv,noheader,nounits'],
                                     check=True, capture_output=True, text=True, timeout=30)
            record['gpu'] = verify_gpu(process.stdout)
        pin = json.loads(args.model_pin.read_text())
        if (pin['repo'] != 'Qwen/Qwen3-14B-Base'
                or pin['revision'] != '0b0bd3732e2c374d483664439ea334928b65f304'):
            raise ValueError('Unexpected base model revision')
        files = {item['path']: {'bytes': item['size'], 'sha256': item['sha256']}
                 for item in pin['files']}
        if len(files) != len(pin['files']):
            raise ValueError('Duplicate base model pin')
        record['model'] = verify_files(args.model_root, files)
        assets = json.loads(args.asset_manifest.read_text())
        record['data'] = verify_files(args.data_root, assets['files'])
        record['passed'] = True
    except Exception as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        record['finished_epoch'] = time.time()
        with args.log.open('a') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')
        print(json.dumps(record, sort_keys=True))
    return 0 if record['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
