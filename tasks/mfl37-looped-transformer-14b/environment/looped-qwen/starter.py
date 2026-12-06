#!/usr/bin/env python3
"""Train the supplied dense starter, export a checkpoint, or evaluate public dev."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_runtime(root=ROOT):
    value = json.loads((root / 'RUNTIME.json').read_text())
    if value.get('schema') != 'looped-qwen/dense-starter-runtime/v1':
        raise ValueError('Unsupported starter runtime')
    return value


def require_execution(runtime):
    if runtime.get('execution_ready') is not True or runtime.get('pending'):
        pending = ', '.join(runtime.get('pending', []))
        raise ValueError('This build is not ready to execute: ' + pending)
    base_sha = runtime['assets'].get('base_stage_receipt_sha256')
    if not isinstance(base_sha, str) or not re.fullmatch('[0-9a-f]{64}', base_sha):
        raise ValueError('Base staging receipt has not been bound')
    if not re.fullmatch(r'[^\s]+@sha256:[0-9a-f]{64}', runtime.get('dependency_image') or ''):
        raise ValueError('Dependency image has not been bound')


def ref(path):
    return {'path': str(path), 'sha256': sha(path)}


def check_execution_clock(started, deadline, now=None):
    now = time.time() if now is None else now
    if not all(math.isfinite(x) for x in (started, deadline, now)):
        raise ValueError('Execution clock must be finite')
    if not 0 < started <= now < deadline or deadline - started > 12 * 3600:
        raise ValueError('Execution must retain an elapsed start and an unexpired 12-hour deadline')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def snapshot_sources(source, destination):
    """Record the actual editable starter; do not require its original hashes."""
    source, destination = Path(source), Path(destination)
    paths = sorted((source / 'training').glob('*.py'))
    paths += sorted((source / 'model/looped_qwen').glob('*.py'))
    if not paths or not (source / 'training/train.py').is_file():
        raise ValueError('Missing trainer source')
    destination.mkdir(parents=True, exist_ok=False)
    records = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected a regular source file: ' + str(path))
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        records[str(relative)] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        if sha(target) != records[str(relative)]['sha256']:
            raise ValueError('Source copy verification failed')
    atomic_json(destination / 'SOURCE_FREEZE.json', {
        'schema': 'looped-qwen/dense-starter-run-source/v1',
        'production_sources': records,
        'scope': 'Actual source snapshot for this run; not a claim of prior validation.',
    })


def train_command(args, runtime, root=ROOT):
    started = args.start_time if args.start_time is not None else time.time()
    if not all(math.isfinite(x) for x in (started, args.deadline)):
        raise ValueError('A finite original start and absolute deadline are required')
    if not 0 < args.deadline - started <= 12 * 3600:
        raise ValueError('Training deadline must be within 12 hours of the original start')
    if args.epochs < 1:
        raise ValueError('Epoch count must be positive')
    output = Path(args.output).resolve()
    source = output / 'source'
    assets = runtime['assets']
    view = assets['views'][str(args.context)]
    argv = [sys.executable, str(source / 'training/launch.py'),
            '--base-model', assets['base_model'],
            '--model-id', runtime['model']['id'],
            '--model-revision', runtime['model']['revision'],
            '--base-manifest', assets['base_stage_receipt'],
            '--base-manifest-sha256', assets['base_stage_receipt_sha256'] or 'PENDING_BASE_STAGE_SHA256',
            '--view-manifest', view['path'], '--view-sha256', view['sha256'],
            '--output', str(output / 'training'),
            '--start-time', str(started), '--deadline', str(args.deadline),
            '--save-reserve-seconds', '1800', '--loop', 'off' if args.no_loop else 'on',
            '--seed', str(args.seed), '--epochs', str(args.epochs),
            '--global-batch-size', '128', '--microbatch-size', '1',
            '--learning-rate', '4e-5', '--warmup-ratio', '0.05',
            '--beta1', '0.9', '--beta2', '0.95', '--epsilon', '1e-8',
            '--weight-decay', '0', '--max-grad-norm', '1',
            '--attention-implementation', 'sdpa', '--ce-chunk', '128',
            '--checkpoint-mode', 'full', '--save-every-steps', '0',
            '--shallow-every', '4', '--halt-weight', '0.05', '--halt-gain', '0.01']
    if bool(args.resume) != bool(args.resume_sha256):
        raise ValueError('Resume needs both checkpoint path and SHA256')
    if args.resume:
        if args.start_time is None:
            raise ValueError('Resume must retain the original --start-time')
        argv += ['--resume', args.resume, '--resume-sha256', args.resume_sha256]
    return {'argv': argv, 'env': {'PYTHONPATH': '/opt/sftlib'},
            'source': str(source), 'original_start_epoch': started,
            'payload_deadline_epoch': args.deadline}


def export_spec(args, runtime, root=ROOT):
    checkpoint = Path(args.checkpoint).resolve()
    if checkpoint.name == 'CHECKPOINT.json':
        checkpoint = checkpoint.parent
    record = json.loads((checkpoint / 'CHECKPOINT.json').read_text())
    run_root = Path(args.run).resolve()
    assets = runtime['assets']
    view_hash = record['binding']['view_sha256']
    matches = [v for v in assets['views'].values() if v['sha256'] == view_hash]
    if len(matches) != 1:
        raise ValueError('Checkpoint does not bind a supplied view')
    spec = {
        'checkpoint': ref(checkpoint / 'CHECKPOINT.json'),
        'base_pin': ref(root / 'metadata/DENSE_PIN.json'),
        'base_stage_receipt': {'path': assets['base_stage_receipt'],
                               'sha256': assets['base_stage_receipt_sha256']},
        'base_assets_dir': assets['base_model'],
        'view_manifest': matches[0],
        'pool_manifest': ref(root / 'metadata/POOL_MANIFEST.json'),
        'split_manifest': ref(root / 'metadata/FROZEN_SPLIT.jsonl'),
        'source_freeze': {**ref(run_root / 'source/SOURCE_FREEZE.json'),
                          'root': str(run_root / 'source')},
        'weight_mode': 'copy',
    }
    if record['binding']['recipe']['loop'] == 'on':
        spec['structure'] = ref(run_root / 'training/DECLARED_STRUCTURE.json')
    elif record['binding']['recipe']['loop'] != 'off':
        raise ValueError('Unknown checkpoint loop mode')
    return spec


def evaluate_command(args, runtime, root=ROOT):
    model = str(Path(args.model).resolve())
    looped = (Path(model) / 'loop_config.json').is_file()
    script = root / ('serving/evaluate_dev.py' if looped else 'serving/evaluator_v2/gen_qwen.py')
    argv = [sys.executable, str(script), '--model', model, '--label', args.label,
            '--set', runtime['assets']['public_dev']['path'], '--out', str(Path(args.output).resolve()),
            '--samples', str(args.samples), '--seed-base', '83060000',
            '--caps', args.caps, '--servers', '8', '--tp', '1']
    if looped:
        argv += ['--depth-mode', args.mode, '--active-sequences', '4']
    elif args.mode != 'off':
        raise ValueError('A native no-loop artifact requires --mode off')
    return {'argv': argv, 'env': {
        'VLLM_USE_V2_MODEL_RUNNER': '0', 'VLLM_USE_FLASHINFER_SAMPLER': '0',
        'PYTHONPATH': str(root / 'serving') + ':/opt/math-parser',
    }}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='Run full fine-tuning on eight GPUs')
    train.add_argument('--output', default='/workspace/run')
    train.add_argument('--no-loop', action='store_true')
    train.add_argument('--context', type=int, choices=(8192, 16384), default=16384)
    train.add_argument('--seed', type=int, default=6106)
    train.add_argument('--epochs', type=int, default=5)
    train.add_argument('--start-time', type=float)
    train.add_argument('--deadline', type=float, required=True)
    train.add_argument('--resume')
    train.add_argument('--resume-sha256')
    train.add_argument('--plan', action='store_true')
    export = commands.add_parser('export', help='Build a self-contained HF serving folder')
    export.add_argument('--run', default='/workspace/run')
    export.add_argument('--checkpoint', required=True)
    export.add_argument('--output', default='/workspace/submission/model')
    export.add_argument('--deadline', type=float, required=True)
    export.add_argument('--plan', action='store_true')
    evaluate = commands.add_parser('evaluate', help='Evaluate the supplied public dev problems')
    evaluate.add_argument('--model', required=True)
    evaluate.add_argument('--output', default='/workspace/dev-results')
    evaluate.add_argument('--label', default='dense-start')
    evaluate.add_argument('--mode', choices=('adaptive', 'deep', 'off'), default='adaptive')
    evaluate.add_argument('--samples', type=int, default=8)
    evaluate.add_argument('--caps', choices=('16384',), default='16384', help='Public dev cap from decoding contract v0.2')
    evaluate.add_argument('--plan', action='store_true')
    commands.add_parser('status', help='Show release and input bindings without loading a model')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    runtime = read_runtime()
    if args.command == 'status':
        print(json.dumps(runtime, indent=2))
        return
    if not args.plan:
        require_execution(runtime)
    if args.command == 'train':
        plan = train_command(args, runtime)
        if not args.plan:
            check_execution_clock(plan['original_start_epoch'], plan['payload_deadline_epoch'])
            source = Path(plan['source'])
            if args.resume:
                if not (source / 'SOURCE_FREEZE.json').is_file():
                    raise ValueError('Resume requires the original source snapshot')
            else:
                snapshot_sources(ROOT / 'runtime', source)
    elif args.command == 'evaluate':
        if args.samples < 1:
            raise ValueError('Sample count must be positive')
        plan = evaluate_command(args, runtime)
    else:
        if not args.plan and not 0 < args.deadline - time.time() <= 12 * 3600:
            raise ValueError('Export needs a finite, unexpired deadline within 12 hours')
        spec = export_spec(args, runtime)
        spec_path = Path(args.run).resolve() / ('EXPORT_SPEC-' + Path(args.checkpoint).name + '.json')
        plan = {'argv': [sys.executable, str(ROOT / 'export/package_checkpoint.py'),
                         '--spec', str(spec_path), '--output', str(Path(args.output).resolve()),
                         '--deadline-epoch', str(args.deadline)], 'env': {}, 'spec': spec}
        if not args.plan:
            atomic_json(spec_path, spec)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    environment = dict(os.environ)
    environment.update(plan['env'])
    environment.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                        'HF_DATASETS_OFFLINE': '1'})
    os.execve(sys.executable, plan['argv'], environment)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
